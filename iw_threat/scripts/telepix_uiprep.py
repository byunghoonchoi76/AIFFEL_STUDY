"""분석관 화면(iw_threat UI)에 띄울 위성영상 판독 화면 자료 만들기.

지역마다 비행장 범위(탐지·정답 점이 있는 곳 + 여백)를 하나로 정하고, 모든 촬영일 영상을 같은 범위로 잘라 JPEG로 저장한다.
같은 범위라서 UI에서 이전/현재 영상을 나란히 놓고 같은 위치를 비교할 수 있다.
점 좌표는 잘라낸 그림 기준(0~1000)으로 저장 → 지도 투영 오차 없이 영상 위에 정확히 표시.

MS-C931 (conda activate rp)
  python telepix_uiprep.py ~/imagery_telepix --run ~/imagery_telepix/_detect/ft_v7_all_typed \\
      --site-thr gwail=0.45 taetan=0.45
  → ~/imagery_telepix/_ui/index.json + <영상ID>.jpg
  iw_threat/.env 에 IMAGERY_UI_DIR=/home/bh8483/imagery_telepix/_ui 를 넣고 docker compose up -d ui

영상 파생물이므로 MS-C931 밖으로 반출하지 말 것 (UI 도 장비 내부·SSH 터널로만 접속)."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from telepix_detect import CLS_ALIAS, load_images, lonlat_to_px, read_geojson, stretch_params  # noqa: E402

SITE_DEFAULT = {"gwail": "fighter", "taetan": "aircraft_an2"}
NORM = 1000.0      # 그림 가로를 1000으로 둔 좌표


def gt_lonlat(p: Path, site_default: str):
    out = []
    if not p.exists():
        return out
    for f in read_geojson(p):
        g = f.get("geometry") or {}
        if g.get("type") != "Point":
            continue
        c = str((f.get("properties") or {}).get("cls") or "aircraft").strip()
        if CLS_ALIAS.get(c) != "aircraft":          # 헬기 제외
            continue
        out.append((g["coordinates"][0], g["coordinates"][1], site_default if c in ("aircraft", "항공기") else c))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--run", type=Path, help="기종이 붙은 탐지 결과 폴더 (telepix_typecls apply 결과)")
    ap.add_argument("--site-thr", nargs="*", default=["gwail=0.45", "taetan=0.45"])
    ap.add_argument("--thr", type=float, default=0.45, help="--site-thr 에 없는 지역의 점수 기준")
    ap.add_argument("--gt", type=Path)
    ap.add_argument("--sites", nargs="*", default=["gwail", "taetan"])
    ap.add_argument("--pad-m", type=float, default=150, help="점 범위 바깥 여백(m)")
    ap.add_argument("--max-px", type=int, default=1800, help="저장 그림 긴 변(px)")
    ap.add_argument("--review-angle", type=float, default=25)
    ap.add_argument("--review-sites", nargs="*", default=["taetan"], help="밀집 주기 기지")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import rasterio
    from PIL import Image

    root = a.root.expanduser().resolve()
    gt_dir = (a.gt or root / "_gt").expanduser().resolve()
    out = (a.out or root / "_ui").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    thr = {k: float(v) for k, v in (kv.split("=") for kv in a.site_thr)}
    dets = defaultdict(list)
    if a.run:
        for r in csv.DictReader((a.run.expanduser() / "detections.csv").open(encoding="utf-8-sig")):
            if r.get("cls", "aircraft") != "aircraft" or float(r["score"]) < thr.get(r["site"], a.thr):
                continue
            ts = r.get("type_score")
            dets[r["image_id"]].append((float(r["lon"]), float(r["lat"]), r.get("type") or SITE_DEFAULT.get(r["site"], "aircraft"),
                                        float(r["score"]), float(ts) if ts not in (None, "") else None,
                                        tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")) if r.get("x0") not in (None, "") else None))
    imgs = load_images(root, a.sites, None, True)
    gts = {im["id"]: gt_lonlat(gt_dir / f"{im['id']}.geojson", SITE_DEFAULT.get(im["site"], "aircraft")) for im in imgs}

    # 1) 지역별 공통 범위 (경위도)
    box = {}
    for site in {im["site"] for im in imgs}:
        pts = [(lo, la) for im in imgs if im["site"] == site for lo, la, *_ in dets[im["id"]] + gts[im["id"]]]
        if not pts:
            continue
        lo, la = np.array(pts).T
        pad_lat = a.pad_m / 111_320
        pad_lon = a.pad_m / (111_320 * np.cos(np.radians(la.mean())))
        box[site] = (lo.min() - pad_lon, la.min() - pad_lat, lo.max() + pad_lon, la.max() + pad_lat)

    # 2) 영상별 같은 범위로 자르기
    index = {"norm": NORM, "sites": {}, "images": []}
    for im in imgs:
        site = im["site"]
        with rasterio.open(im["tif_path"]) as ds:
            if site in box:
                w0, s0, e0, n0 = box[site]
                xy = lonlat_to_px(ds, [w0, e0, w0, e0], [n0, n0, s0, s0])
                xs, ys = [p[0] for p in xy], [p[1] for p in xy]
                x0, x1 = max(int(min(xs)), 0), min(int(max(xs)) + 1, ds.width)
                y0, y1 = max(int(min(ys)), 0), min(int(max(ys)) + 1, ds.height)
            else:
                x0, y0, x1, y1 = 0, 0, ds.width, ds.height
            if x1 - x0 < 10 or y1 - y0 < 10:
                print(f"건너뜀 {site} {im['acquired'][:10]} (범위가 영상 밖)")
                continue
            s = max(x1 - x0, y1 - y0) / a.max_px
            ow, oh = max(1, int((x1 - x0) / max(s, 1))), max(1, int((y1 - y0) / max(s, 1)))
            bands, lo_, hi_ = stretch_params(ds)
            from rasterio.windows import Window
            arr = ds.read(bands, window=Window(x0, y0, x1 - x0, y1 - y0), out_shape=(3, oh, ow)).astype("float32")
            valid = arr.max(0) > 0
            rgb = (((arr - lo_[:, None, None]) / (hi_ - lo_)[:, None, None]).clip(0, 1) * 255).astype("uint8").transpose(1, 2, 0)
            rgb[~valid] = 0
            Image.fromarray(rgb).save(out / f"{im['id']}.jpg", quality=82)
            res = abs(ds.transform.a) or 0.5

            def norm(lst):
                if not lst:
                    return []
                p = lonlat_to_px(ds, [q[0] for q in lst], [q[1] for q in lst])
                return [{"x": round((px - x0) / (x1 - x0) * NORM, 2), "y": round((py - y0) / (x1 - x0) * NORM, 2),
                         "type": q[2], **({"score": round(q[3], 2)} if len(q) > 3 else {}),
                         **({"type_score": round(q[4], 2)} if len(q) > 4 and q[4] is not None else {}),
                         # 탐지 박스(원본 화소 → 그림 좌표): 모델이 예측한 실제 크기·위치
                         **({"box": [round((q[5][0] - x0) / (x1 - x0) * NORM, 2), round((q[5][1] - y0) / (x1 - x0) * NORM, 2),
                                     round((q[5][2] - x0) / (x1 - x0) * NORM, 2), round((q[5][3] - y0) / (x1 - x0) * NORM, 2)]}
                            if len(q) > 5 and q[5] else {})}
                        for (px, py), q in zip(p, lst) if x0 <= px < x1 and y0 <= py < y1]
            d, g = norm(dets[im["id"]]), norm(gts[im["id"]])
        va = float(im.get("view_angle") or 0)
        why = ([f"경사 {va:g}°"] if va >= a.review_angle else []) + (["밀집 주기"] if site in a.review_sites else [])
        rec = {"id": im["id"], "site": site, "acquired": im["acquired"], "view_angle": va, "gsd": im.get("gsd"),
               "jpg": f"{im['id']}.jpg", "w": NORM, "h": round((y1 - y0) / (x1 - x0) * NORM, 2),
               "m_per_unit": round((x1 - x0) * res / NORM, 4), "dets": d, "gt": g,
               "auto": dict(Counter(p["type"] for p in d)), "confirmed": dict(Counter(p["type"] for p in g)) if gts[im["id"]] else None,
               "review": " · ".join(why)}
        index["images"].append(rec)
        print(f"{site:7} {im['acquired'][:10]}  자동 {rec['auto']}  확인 {rec['confirmed']}  {ow}x{oh}px")
    index["sites"] = {k: {"bbox_lonlat": [round(v, 6) for v in b]} for k, b in box.items()}
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out}/index.json + 영상 {len(index['images'])}장")
    print(f"iw_threat/.env 에  IMAGERY_UI_DIR={out}  추가 후  docker compose up -d ui")


if __name__ == "__main__":
    main()
