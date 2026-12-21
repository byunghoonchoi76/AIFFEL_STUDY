#!/usr/bin/env python3
"""정답 점 → SAM 마스크 자동 생성 (세그멘테이션 학습·기종 크기 측정용).

분석관이 찍은 정답 점(_gt/<영상ID>.geojson)을 SAM 에 점 프롬프트로 넣어 항공기 윤곽 마스크를 만든다.
- 양성 점: 그 항공기 정답 점 / 음성 점: 잘라낸 범위 안의 이웃 항공기 정답 점 → 줄지어 붙은 An-2 를 서로 떼어 냄
- 마스크마다 면적·긴 변·짧은 변(m)을 재고, 이상한 것에 표시: 점 밖 / 가장자리 닿음(배경으로 번짐) / 너무 큼·작음 / 이웃과 겹침
- 확인용 이미지(_masks/_review/<영상ID>.jpg): 초록 = 정상, 빨강 = 확인 필요

모델: 기본 sam2.1_b.pt (Meta SAM 2.1, Ultralytics 가 처음 실행 때 내려받음). 가벼운 것: mobile_sam.pt
텔레픽스 영상·마스크·확인 이미지는 MS-C931 밖으로 내보내지 않는다.

  python telepix_sam.py ~/imagery_telepix --sites taetan --ids 20230907_054930_ssc6_u0002   # 한 장으로 품질 확인
  python telepix_sam.py ~/imagery_telepix                                                     # 정답 있는 영상 전체
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telepix_detect import CLS_ALIAS, lonlat_to_px, read_geojson, stretch_params  # noqa: E402

FLAG_KO = {"": "정상", "miss": "점 밖", "border": "가장자리 닿음", "big": "너무 큼", "small": "너무 작음",
           "overlap": "이웃과 겹침", "empty": "마스크 없음"}


def gt_points(p: Path, ds):
    feats = [f for f in read_geojson(p) if f.get("geometry") and f["geometry"]["type"] == "Point"]
    feats = [f for f in feats if CLS_ALIAS.get(str((f.get("properties") or {}).get("cls") or "aircraft").strip()) == "aircraft"]
    xy = [f["geometry"]["coordinates"][:2] for f in feats]
    cls = [str((f.get("properties") or {}).get("cls") or "aircraft") for f in feats]
    return lonlat_to_px(ds, [c[0] for c in xy], [c[1] for c in xy]), cls


def pixel_m(ds) -> float:
    if ds.crs and ds.crs.is_geographic:                 # 경위도 영상이면 위도 보정해 m 로
        lat = (ds.bounds.top + ds.bounds.bottom) / 2
        return abs(ds.res[0]) * 111320 * np.cos(np.radians(lat))
    return abs(ds.res[0])


def best_component(mask: np.ndarray, x: int, y: int):
    """점이 들어 있는 연결 영역(없으면 가장 가까운 영역)만 남김."""
    import cv2
    n, lab = cv2.connectedComponents(mask.astype("uint8"))
    if n <= 1:
        return None, "empty"
    h, w = mask.shape
    if 0 <= y < h and 0 <= x < w and lab[y, x] > 0:
        return lab == lab[y, x], ""
    ys, xs = np.nonzero(lab)
    i = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
    return lab == lab[ys[i], xs[i]], "miss"


def run_image(model, ds, pts, cls, a, pm):
    import cv2
    from rasterio.windows import Window
    bands, lo, hi = stretch_params(ds)
    C = int(round(a.crop_m / pm))                       # 잘라낼 범위(화소)
    out = []
    for i, (px, py) in enumerate(pts):
        x0, y0 = int(round(px - C / 2)), int(round(py - C / 2))
        raw = ds.read(bands, window=Window(x0, y0, C, C), boundless=True, fill_value=0).astype("float32")
        img = (((raw - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1) * 255).astype("uint8").transpose(1, 2, 0)
        cx, cy = px - x0, py - y0
        neg = [(qx - x0, qy - y0) for j, (qx, qy) in enumerate(pts)
               if j != i and 0 <= qx - x0 < C and 0 <= qy - y0 < C][: a.max_neg]
        prompt = [[cx, cy]] + [list(q) for q in neg]
        labels = [1] + [0] * len(neg)
        B = a.box_m / pm / 2
        box = [max(0, cx - B), max(0, cy - B), min(C - 1, cx + B), min(C - 1, cy + B)]
        if a.prompt == "box":   # 점 둘레 고정 크기 박스: 동체만 잡히는 문제 완화
            res = model.predict(source=np.ascontiguousarray(img[:, :, ::-1]), bboxes=[box],
                                imgsz=a.imgsz, verbose=False, device=a.device)
        else:
            res = model.predict(source=np.ascontiguousarray(img[:, :, ::-1]), points=[prompt], labels=[labels],
                                imgsz=a.imgsz, verbose=False, device=a.device)
        m = res[0].masks.data[0].cpu().numpy() > 0.5 if res and res[0].masks is not None and len(res[0].masks.data) else None
        if m is not None and m.shape != (C, C):
            m = cv2.resize(m.astype("uint8"), (C, C), interpolation=cv2.INTER_NEAREST) > 0
        if m is not None and a.prompt == "box":   # 박스 밖(이웃 항공기)은 잘라냄
            keep = np.zeros_like(m); keep[int(box[1]):int(box[3]) + 1, int(box[0]):int(box[2]) + 1] = True
            m = m & keep
        rec = {"i": i, "px": px, "py": py, "cls": cls[i], "x0": x0, "y0": y0, "C": C, "img": img, "mask": None,
               "area_m2": 0.0, "long_m": 0.0, "short_m": 0.0, "flag": "empty"}
        if m is not None and m.any():
            comp, flag = best_component(m, int(round(cx)), int(round(cy)))
            if comp is not None:
                rec["mask"] = comp
                area = float(comp.sum()) * pm * pm
                cnts, _ = cv2.findContours(comp.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                (_, _), (w, h), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
                rec.update(area_m2=round(area, 1), long_m=round(max(w, h) * pm, 1), short_m=round(min(w, h) * pm, 1))
                edge = comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any()
                rec["flag"] = flag or ("border" if edge else "big" if area > a.max_area else "small" if area < a.min_area else "")
        out.append(rec)
    # 이웃과 겹침: 영상 좌표에서 다른 마스크와 겹치는 비율
    for r in out:
        if r["mask"] is None or r["flag"]:
            continue
        ys, xs = np.nonzero(r["mask"])
        mine = set(zip((xs + r["x0"]).tolist(), (ys + r["y0"]).tolist()))
        for q in out:
            if q is r or q["mask"] is None or abs(q["px"] - r["px"]) > r["C"] or abs(q["py"] - r["py"]) > r["C"]:
                continue
            qy, qx = np.nonzero(q["mask"])
            inter = len(mine & set(zip((qx + q["x0"]).tolist(), (qy + q["y0"]).tolist())))
            if inter / max(len(mine), 1) > a.max_overlap:
                r["flag"] = "overlap"
                break
    return out


def to_geojson(recs, ds):
    import cv2
    from rasterio.warp import transform
    feats = []
    for r in recs:
        if r["mask"] is None:
            continue
        cnts, _ = cv2.findContours(r["mask"].astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        if len(c) < 3:
            continue
        xs, ys = zip(*[ds.transform * (float(x) + r["x0"] + 0.5, float(y) + r["y0"] + 0.5) for x, y in c])
        lons, lats = transform(ds.crs, "EPSG:4326", list(xs), list(ys))
        ring = [[round(lo, 7), round(la, 7)] for lo, la in zip(lons, lats)]
        ring.append(ring[0])
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {"cls": r["cls"], "area_m2": r["area_m2"], "long_m": r["long_m"], "short_m": r["short_m"],
                                     "flag": r["flag"], "point_index": r["i"]}})
    return {"type": "FeatureCollection", "features": feats}


def review_sheet(recs, path: Path, title: str, cell=128, cols=10):
    import cv2
    from PIL import Image, ImageDraw
    if not recs:
        return
    rows = (len(recs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 16) + 24), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    d.text((6, 4), title, fill=(230, 230, 230))
    for k, r in enumerate(recs):
        im = r["img"].copy()
        if r["mask"] is not None:
            cnts, _ = cv2.findContours(r["mask"].astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cnts, -1, (60, 220, 90) if not r["flag"] else (240, 60, 60), 1)
        c = r["C"] / 2
        cv2.drawMarker(im, (int(c), int(c)), (255, 210, 60), cv2.MARKER_CROSS, 6, 1)
        tile = Image.fromarray(im).resize((cell, cell), Image.NEAREST)
        x, y = (k % cols) * cell, 24 + (k // cols) * (cell + 16)
        sheet.paste(tile, (x, y))
        lab = f"#{r['i']} {r['long_m']:.0f}x{r['short_m']:.0f}m" + (f" {r['flag']}" if r["flag"] else "")  # 확인용 이미지는 영문(글꼴 문제)
        d.text((x + 3, y + cell + 2), lab, fill=(240, 90, 90) if r["flag"] else (200, 200, 200))
    sheet.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--gt", type=Path, help="정답 점 폴더 (기본 <root>/_gt)")
    ap.add_argument("--out", type=Path, help="결과 폴더 (기본 <root>/_masks)")
    ap.add_argument("--sites", nargs="*")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--model", default="sam2.1_b.pt", help="sam2.1_b.pt(기본) · sam2.1_l.pt · mobile_sam.pt")
    ap.add_argument("--crop-m", type=float, default=60, help="항공기 하나를 볼 때 잘라내는 범위(m). An-2 날개폭 18m")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--prompt", choices=["point", "box"], default="box",
                    help="box(기본): 점 둘레 --box-m 크기 박스로 프롬프트 · point: 점 + 이웃 음성 점")
    ap.add_argument("--box-m", type=float, default=22, help="박스 프롬프트 한 변(m). An-2 날개폭 18m → 22, 전투기만이면 16")
    ap.add_argument("--max-neg", type=int, default=8, help="음성 점(이웃 항공기) 최대 개수")
    ap.add_argument("--min-area", type=float, default=15, help="이보다 작은 마스크는 확인 필요(m²)")
    ap.add_argument("--max-area", type=float, default=400, help="이보다 큰 마스크는 확인 필요(m²). An-2 약 70~110m²")
    ap.add_argument("--max-overlap", type=float, default=0.2, help="이웃 마스크와 겹치는 비율이 이보다 크면 확인 필요")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import rasterio
    from ultralytics import SAM
    root = a.root.expanduser().resolve()
    gt = (a.gt or root / "_gt").expanduser().resolve()
    out = (a.out or root / "_masks").expanduser().resolve()
    (out / "_review").mkdir(parents=True, exist_ok=True)
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig"))}
    ids = [p.stem for p in sorted(gt.glob("*.geojson")) if p.stem in inv
           and (not a.sites or inv[p.stem]["site"] in a.sites) and (not a.ids or p.stem in a.ids)]
    if not ids:
        raise SystemExit(f"정답 점 파일이 있는 영상이 없습니다 ({gt})")
    model = SAM(a.model)
    rows, tot = [], {"n": 0, "flag": 0}
    for iid in sorted(ids, key=lambda i: inv[i]["acquired"]):
        r_inv = inv[iid]
        with rasterio.open(root / r_inv["tif"]) as ds:
            pm = pixel_m(ds)
            pts, cls = gt_points(gt / f"{iid}.geojson", ds)
            recs = run_image(model, ds, pts, cls, a, pm) if pts else []
            (out / f"{iid}.geojson").write_text(json.dumps(to_geojson(recs, ds), ensure_ascii=False), encoding="utf-8")
        nf = sum(1 for r in recs if r["flag"])
        ok = [r for r in recs if not r["flag"]]
        med = (f"정상 마스크 중앙값 {np.median([r['long_m'] for r in ok]):.1f}x{np.median([r['short_m'] for r in ok]):.1f}m, "
               f"{np.median([r['area_m2'] for r in ok]):.0f}m²") if ok else "정상 마스크 없음"
        title = f"{r_inv['site']} {r_inv['acquired'][:10]} {iid} · 항공기 {len(recs)} · 확인 필요 {nf} · {med}"
        med_en = (f"median ok {np.median([r['long_m'] for r in ok]):.1f}x{np.median([r['short_m'] for r in ok]):.1f}m" if ok else "no ok mask")
        review_sheet(recs, out / "_review" / f"{iid}.jpg",
                     f"{r_inv['site']} {r_inv['acquired'][:10]} {iid} | aircraft {len(recs)} | flagged {nf} | {med_en} | prompt {a.prompt}")
        print(title, flush=True)
        for r in recs:
            rows.append({"image_id": iid, "site": r_inv["site"], "date": r_inv["acquired"][:10], "point": r["i"], "cls": r["cls"],
                         "area_m2": r["area_m2"], "long_m": r["long_m"], "short_m": r["short_m"], "flag": FLAG_KO[r["flag"]]})
        tot["n"] += len(recs)
        tot["flag"] += nf
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image_id"])
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        if r["flag"] != FLAG_KO[""]:
            by[r["flag"]] = by.get(r["flag"], 0) + 1
    print(f"\n전체 항공기 {tot['n']} · 확인 필요 {tot['flag']} ({', '.join(f'{k} {v}' for k, v in sorted(by.items(), key=lambda kv: -kv[1]))})")
    print(f"저장: {out}/<영상ID>.geojson, summary.csv, _review/<영상ID>.jpg")


if __name__ == "__main__":
    main()
