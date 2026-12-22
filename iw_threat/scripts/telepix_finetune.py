"""텔레픽스 영상 추가 학습 — 분석관 판정(O/X)과 정답 점을 YOLO 학습 데이터로 바꿔 RarePlanes 모델을 미세조정.

1) 학습 데이터 만들기
  python telepix_finetune.py build ~/imagery_telepix ~/imagery_telepix/_detect/yolo_v1_gwail ~/datasets/tpx_ft_v1 \
      --val-dates 2026-10-11 2023-04-08
  여러 지역 판정 합치기 + 지역 단위 검증 예:
  python telepix_finetune.py build ~/imagery_telepix _detect/yolo_v1_gwail _detect/ft_v2_taetan ~/datasets/tpx_ft_v3 \
      --val-dates gwail:2026-10-11 taetan:2023-09-07
    - 정답(양성): review.xlsx 의 O 박스 + _gt/<영상ID>.geojson 의 점(놓친 항공기, 고정 크기 박스로 변환)
    - 배경(음성): X 박스 주변 타일 + 영상별 무작위 배경 타일   ('?' 가 들어간 타일은 버림)
    - 학습/검증은 촬영일 단위로 나눔. 검증 날짜 영상은 학습에 전혀 쓰지 않음
    - RarePlanes 타일 일부를 섞어 기존 성능이 무너지지 않게 함
    - 정답이 완전한 영상만 씀: _gt/<영상ID>.geojson 이 있거나, '누락' 시트에 0 을 적은 영상
      (놓친 항공기가 표시되지 않은 영상을 쓰면 그 항공기를 '배경'으로 잘못 배움)

2) 학습 + 전후 비교 평가
  python telepix_finetune.py train ~/datasets/tpx_ft_v1/data.yaml --root ~/imagery_telepix --name ft_v1
    → ~/models/telepix/ft_v1/weights/best.pt
    → 검증 날짜 영상에 대해 기존 모델(rp_y11s)과 새 모델을 같은 정답으로 평가해 나란히 출력

주의: 지금은 과일 한 곳만 판정했으므로 학습·검증이 같은 비행장이다(배경이 같아 성능이 실제보다 좋게 나옴).
다른 비행장(예: 태탄·초도 인근) 영상으로 따로 확인해야 일반화 성능을 말할 수 있다.
텔레픽스 영상으로 만든 타일·가중치는 MS-C931 밖으로 내보내지 않는다."""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from telepix_detect import lonlat_to_px, read_geojson, stretch_params, CLS_ALIAS  # noqa: E402

GSD = 0.5


# ----------------------------------------------------------------- 판정 읽기
def read_review(run: Path):
    """review.xlsx → {영상ID: {"O": [(lat, lon, score)], "X": [...], "?": [...]}}, {영상ID: 놓친 수 or None}"""
    from openpyxl import load_workbook
    wb = load_workbook(run / "review" / "review.xlsx", data_only=True)
    judged = defaultdict(lambda: {"O": [], "X": [], "?": []})
    for r in wb["판정"].iter_rows(min_row=2, values_only=True):
        if not r[0]:
            continue
        j = str(r[9] or "").strip().upper()
        if j in ("O", "X", "?"):
            judged[r[1]][j].append((float(r[7]), float(r[8]), float(r[5])))
    miss = {}
    for r in wb["누락"].iter_rows(min_row=2, values_only=True):
        if r[0]:
            v = str(r[4] if r[4] is not None else "").strip()
            miss[r[0]] = int(float(v)) if v.replace(".", "", 1).isdigit() else None
    return judged, miss


def match_boxes(dets: list[dict], items: list[tuple]) -> list[tuple]:
    """판정표 (위도, 경도, 점수) → detections.csv 의 같은 박스(px)."""
    out = []
    for lat, lon, sc in items:
        best = min(dets, key=lambda d: (float(d["lat"]) - lat) ** 2 + (float(d["lon"]) - lon) ** 2
                   + ((float(d["score"]) - sc) * 1e-4) ** 2, default=None)
        if best is not None and abs(float(best["lat"]) - lat) < 2e-5 and abs(float(best["lon"]) - lon) < 2e-5:
            out.append(tuple(float(best[k]) for k in ("x0", "y0", "x1", "y1")))
    return out


def gt_points_typed(p: Path, ds, default_type: str):
    """정답 점 + 기종. 기종 없는 점('aircraft')은 지역 기본 기종, 헬기는 제외."""
    out = []
    for f in read_geojson(p):
        if not (f.get("geometry") and f["geometry"]["type"] == "Point"):
            continue
        c = str((f.get("properties") or {}).get("cls") or "aircraft").strip()
        if CLS_ALIAS.get(c) != "aircraft":
            continue
        out.append((f["geometry"]["coordinates"][:2], default_type if c in ("aircraft", "항공기") else c))
    xy = lonlat_to_px(ds, [c[0][0] for c in out], [c[0][1] for c in out])
    return [(x, y, t) for (x, y), (_, t) in zip(xy, out)]


def gt_points_raw(p: Path, ds):
    """정답 점 + 원래 표시(cls 그대로, 헬기 포함)."""
    feats = [f for f in read_geojson(p) if f.get("geometry") and f["geometry"]["type"] == "Point"]
    cls = [str((f.get("properties") or {}).get("cls") or "aircraft").strip() for f in feats]
    xy = lonlat_to_px(ds, [f["geometry"]["coordinates"][0] for f in feats], [f["geometry"]["coordinates"][1] for f in feats])
    return [(x, y, c) for (x, y), c in zip(xy, cls)]


def gt_points(p: Path, ds):
    feats = [f for f in read_geojson(p) if f.get("geometry") and f["geometry"]["type"] == "Point"]
    feats = [f for f in feats if CLS_ALIAS.get(str((f.get("properties") or {}).get("cls") or "aircraft").strip()) == "aircraft"]
    xy = [f["geometry"]["coordinates"][:2] for f in feats]
    return lonlat_to_px(ds, [c[0] for c in xy], [c[1] for c in xy])


# ----------------------------------------------------------------- 타일
def labels_in(boxes, x0, y0, size, min_vis):
    keep = []
    for bx0, by0, bx1, by1, *c in boxes:
        ix0, iy0, ix1, iy1 = max(bx0, x0), max(by0, y0), min(bx1, x0 + size), min(by1, y0 + size)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (ix1 - ix0) * (iy1 - iy0) / max((bx1 - bx0) * (by1 - by0), 1e-6) >= min_vis:
            keep.append((ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0, c[0] if c else 0))
    return keep


def touches(boxes, x0, y0, size):
    return any(b[2] > x0 and b[0] < x0 + size and b[3] > y0 and b[1] < y0 + size for b in boxes)


def cmd_build(a):
    import rasterio
    from PIL import Image
    from rasterio.windows import Window
    root, out = a.root.expanduser().resolve(), a.out.expanduser().resolve()
    runs = [r.expanduser().resolve() for r in a.run_dir]
    gt_dir = (a.gt or root / "_gt").expanduser().resolve()
    if out.exists() and not (out / "data.yaml").exists():   # 이전 build 가 중간에 멈춘 폴더
        print(f"미완성 폴더를 지우고 다시 만듭니다: {out}")
        shutil.rmtree(out)
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"이미 있습니다: {out}  (--overwrite 로 덮어쓰기)")
        shutil.rmtree(out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    (out / "gt").mkdir()
    rng = random.Random(a.seed)
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig"))}
    boxes = defaultdict(lambda: {"O": [], "X": [], "?": []})   # 영상ID → 판정별 박스(px), 여러 탐지 결과를 합침
    miss = {}
    for run in runs:
        dets = defaultdict(list)
        for r in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")):
            dets[r["image_id"]].append(r)
        if not (run / "review" / "review.xlsx").exists():
            print(f"주의: 판정표 없음, 건너뜀: {run}")
            continue
        judged, m = read_review(run)
        for iid, j in judged.items():
            for k in ("O", "X", "?"):
                boxes[iid][k] += match_boxes(dets[iid], j[k])
        for iid, v in m.items():
            if v is not None or iid not in miss:
                miss[iid] = v
    auto = defaultdict(list)   # 자동 오답: 정답이 완전한 영상에서 정답 점이 없는 고득점 탐지 (예: 행군 중인 병력 대열)
    for run in [r.expanduser().resolve() for r in (a.auto_neg or [])]:
        for r in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")):
            if float(r["score"]) >= a.auto_neg_thr:
                auto[r["image_id"]].append(tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")))
    ids = sorted(set(boxes) | {p.stem for p in gt_dir.glob("*.geojson") if p.stem in inv},
                 key=lambda i: inv[i]["acquired"])
    def site_val(spec, site, default):
        for kv in spec or []:
            k, _, v = kv.partition("=")
            if k == site:
                return float(v)
        return default
    T = a.tile
    site_default = dict(kv.split("=") for kv in (a.site_default or []))
    type_box = {k: float(v) for k, v in (kv.split("=") for kv in (a.type_box_m or []))}
    type_weight = {k: float(v) for k, v in (kv.split("=") for kv in (a.type_weight or []))}
    if a.gt_typed and a.types:
        raise SystemExit("--gt-typed 는 단일 클래스용입니다 (--types 와 함께 쓰지 않음)")
    type_n = defaultdict(lambda: defaultdict(int))
    if a.types and a.rp_n:
        print("기종 모드: RarePlanes 는 기종 라벨이 없어 섞지 않습니다 (--rp-n 0)")
        a.rp_n = 0
    stats, used, skipped = defaultdict(lambda: defaultdict(int)), [], []
    for iid in ids:
        r_inv = inv[iid]
        date = r_inv["acquired"][:10]
        gt_p = gt_dir / f"{iid}.geojson"
        if not gt_p.exists() and miss.get(iid) != 0:
            skipped.append(f"{date} {iid}  (정답 불완전: _gt 파일 없음, 누락 시트 {miss.get(iid)})")
            continue
        site = r_inv["site"]
        split = "val" if any(v in (date, site, f"{site}:{date}") for v in a.val_dates) else "train"
        j = boxes.get(iid, {"O": [], "X": [], "?": []})
        pos, neg, unk = (list(dict.fromkeys(tuple(round(v) for v in b) for b in j[k])) for k in ("O", "X", "?"))
        pos_w = []
        with rasterio.open(root / r_inv["tif"]) as ds:
            n_auto = 0
            if a.types:                                     # 기종 모드: 정답 점의 기종으로만 라벨 (판정표 O 박스는 기종이 없어 안 씀)
                if not gt_p.exists():
                    skipped.append(f"{date} {iid}  (기종 모드는 _gt 정답 필요)")
                    continue
                pos = []
                tp = gt_points_typed(gt_p, ds, site_default.get(site, "unknown"))
                for gx, gy, t in tp:
                    if t in a.types:
                        hb = type_box.get(t, a.box_m) / GSD / 2
                        pos.append((gx - hb, gy - hb, gx + hb, gy + hb, a.types.index(t)))
                        type_n[split][t] += 1
                    else:                                   # 미상·목록 밖 기종: 그 주변 타일은 건너뜀(틀린 라벨 방지)
                        hb = a.box_m / GSD / 2
                        unk.append((gx - hb, gy - hb, gx + hb, gy + hb))
                        type_n[split]["(제외) " + t] += 1
                gpts = [(x, y) for x, y, _ in tp]
                if split == "train":
                    m = a.auto_neg_margin
                    for b in auto.get(iid, []):
                        if not any(b[0] - m <= gx <= b[2] + m and b[1] - m <= gy <= b[3] + m for gx, gy in gpts) \
                                and not any(abs(b[0] - c[0]) < 2 and abs(b[1] - c[1]) < 2 for c in neg):
                            neg.append(tuple(round(v) for v in b))
                            n_auto += 1
            elif gt_p.exists() and a.gt_typed:              # v7: 기종 확인된 정답만으로 단일 클래스 라벨
                pos, pos_w = [], []
                for gx, gy, c in gt_points_raw(gt_p, ds):
                    if CLS_ALIAS.get(c) == "aircraft":
                        t = site_default.get(site, "unknown") if c in ("aircraft", "항공기") else c
                        hb = type_box.get(t, site_val(a.site_box_m, site, a.box_m)) / GSD / 2
                        pos.append((gx - hb, gy - hb, gx + hb, gy + hb, 0))
                        pos_w.append(type_weight.get(t, 1.0))
                        type_n[split][t] += 1
                    elif c == "helicopter" and a.heli_neg and split == "train":   # 헬기 = 항공기 아님 (오답 예시)
                        hb = a.heli_box_m / GSD / 2
                        neg.append((round(gx - hb), round(gy - hb), round(gx + hb), round(gy + hb)))
                        type_n[split]["(오답) helicopter"] += 1
                gpts = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in pos]
                if split == "train":
                    m = a.auto_neg_margin
                    for b in auto.get(iid, []):
                        if not any(b[0] - m <= gx <= b[2] + m and b[1] - m <= gy <= b[3] + m for gx, gy in gpts) \
                                and not any(abs(b[0] - c[0]) < 2 and abs(b[1] - c[1]) < 2 for c in neg):
                            neg.append(tuple(round(v) for v in b))
                            n_auto += 1
            elif gt_p.exists():
                gpts = list(gt_points(gt_p, ds))
                for gx, gy in gpts:
                    if not any(b[0] - 4 <= gx <= b[2] + 4 and b[1] - 4 <= gy <= b[3] + 4 for b in pos):
                        hb = site_val(a.site_box_m, site, a.box_m) / GSD / 2
                        pos.append((gx - hb, gy - hb, gx + hb, gy + hb))
                if split == "train":                       # 검증 영상은 평가가 공정하도록 제외
                    m = a.auto_neg_margin
                    for b in auto.get(iid, []):
                        if not any(b[0] - m <= gx <= b[2] + m and b[1] - m <= gy <= b[3] + m for gx, gy in gpts) \
                                and not any(abs(b[0] - c[0]) < 2 and abs(b[1] - c[1]) < 2 for c in neg):
                            neg.append(tuple(round(v) for v in b))
                            n_auto += 1
            # 검증용 정답 점 (eval 에 사용)
            if split == "val":
                cx = [(b[0] + b[2]) / 2 for b in pos]
                cy = [(b[1] + b[3]) / 2 for b in pos]
                from rasterio.warp import transform
                xs, ys = zip(*[ds.transform * (x, y) for x, y in zip(cx, cy)]) if pos else ((), ())
                lons, lats = transform(ds.crs, "EPSG:4326", list(xs), list(ys)) if pos else ([], [])
                names = a.types or ["aircraft"]
                (out / "gt" / f"{iid}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lo, la]},
                     "properties": {"cls": names[b[4]] if len(b) > 4 else "aircraft"}}
                    for lo, la, b in zip(lons, lats, pos)]}), encoding="utf-8")
            bands, lo, hi = stretch_params(ds)
            W, H = ds.width, ds.height
            R = int(round(T / a.upscale))                  # 원본에서 잘라낼 범위(화소). 확대 입력이면 T 보다 작다
            centers = []
            for i_b, b in enumerate(pos):
                w_b = (pos_w[i_b] if pos_w and split == "train" else 1)
                for _ in range(int(round(a.pos_tiles * w_b * (site_val(a.site_weight, site, 1) if split == "train" else 1)))):
                    centers.append(((b[0] + b[2]) / 2 + rng.uniform(-0.3, 0.3) * R, (b[1] + b[3]) / 2 + rng.uniform(-0.3, 0.3) * R))
            for b in neg:
                centers.append(((b[0] + b[2]) / 2 + rng.uniform(-0.15, 0.15) * R, (b[1] + b[3]) / 2 + rng.uniform(-0.15, 0.15) * R))
            for _ in range(a.bg_per_image):
                centers.append((rng.uniform(R / 2, max(W - R / 2, R / 2)), rng.uniform(R / 2, max(H - R / 2, R / 2))))
            n_t = 0
            for k, (cx, cy) in enumerate(centers):
                x0 = int(min(max(cx - R / 2, 0), max(W - R, 0)))
                y0 = int(min(max(cy - R / 2, 0), max(H - R, 0)))
                if touches(unk, x0, y0, R):
                    stats[split]["skip_?"] += 1
                    continue
                raw = ds.read(bands, window=Window(x0, y0, R, R), boundless=True, fill_value=0)
                valid = raw.max(0) > 0                      # 영상 밖(0) 판단은 늘이기 전 원본으로
                if valid.mean() < 0.5:
                    continue
                img = (((raw.astype("float32") - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1) * 255
                       ).astype("uint8").transpose(1, 2, 0)
                img[~valid] = 0                              # 탐지(tiles)와 같은 처리
                if R != T:                                   # 확대 입력: 라벨은 비율 좌표라 그대로
                    img = np.asarray(Image.fromarray(img).resize((T, T), Image.BICUBIC))
                keep = labels_in(pos, x0, y0, R, a.min_vis)
                name = f"tpx_{r_inv['site']}_{date}_{iid[-12:]}_{k:04d}"
                Image.fromarray(img).save(out / "images" / split / f"{name}.png")
                (out / "labels" / split / f"{name}.txt").write_text(
                    "".join(f"{b[4]} {(b[0] + b[2]) / 2 / R:.6f} {(b[1] + b[3]) / 2 / R:.6f} {(b[2] - b[0]) / R:.6f} "
                            f"{(b[3] - b[1]) / R:.6f}\n" for b in keep))
                stats[split]["pos_tiles" if keep else "neg_tiles"] += 1
                n_t += 1
                if split == "train" and a.repeat > 1:          # 텔레픽스 타일 비중 높이기
                    for rep in range(1, a.repeat):
                        for sub, ext in (("images", ".png"), ("labels", ".txt")):
                            (out / sub / split / f"{name}_r{rep}{ext}").symlink_to(out / sub / split / f"{name}{ext}")
            stats[split]["aircraft"] += len(pos)
            stats[split]["images"] += 1
            used.append(f"{split:5} {date} {r_inv['site']} {iid}  항공기 {len(pos)} · 오탐 {len(neg)}(자동 {n_auto}) · ? {len(unk)} → 타일 {n_t}")
    if not stats["val"]["images"]:
        print("주의: 검증 날짜 영상 중 정답이 완전한 것이 없습니다 (--val-dates, _gt 확인)")
    if not stats["train"]["images"]:
        shutil.rmtree(out, ignore_errors=True)
        raise SystemExit("학습에 쓸 영상이 없습니다. _gt/<영상ID>.geojson 을 만들거나 '누락' 시트에 0 을 적으세요.\n" + "\n".join(skipped))
    # RarePlanes 섞기
    n_rp = 0
    rp = a.rp.expanduser().resolve() if a.rp else None
    if rp and (rp / "images" / "train").exists() and a.rp_n:
        imgs = sorted((rp / "images" / "train").glob("*.jpg"))
        rng.shuffle(imgs)
        for p in imgs[: a.rp_n]:
            lab = rp / "labels" / "train" / f"{p.stem}.txt"
            if lab.exists():
                (out / "images" / "train" / f"rp_{p.name}").symlink_to(p)
                (out / "labels" / "train" / f"rp_{p.stem}.txt").symlink_to(lab)
                n_rp += 1
    names = a.types or ["aircraft"]
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n"
                                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
    val_ids = [u.split()[3] for u in used if u.startswith("val")]
    (out / "val_ids.txt").write_text("\n".join(val_ids), encoding="utf-8")
    info = {"train": dict(stats["train"]), "val": dict(stats["val"]), "rareplanes_tiles": n_rp,
            "repeat": a.repeat, "val_dates": a.val_dates, "box_m": a.box_m, "upscale": a.upscale, "runs": [str(r) for r in runs],
            "types": a.types or [], "type_box_m": type_box, "gt_typed": a.gt_typed, "type_weight": type_weight if a.gt_typed else {}, "type_counts": {k: dict(v) for k, v in type_n.items()}}
    (out / "build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(used))
    if skipped:
        print("\n제외(정답 불완전):\n  " + "\n  ".join(skipped))
    print(f"\n학습: 영상 {stats['train']['images']} · 항공기 {stats['train']['aircraft']} · 양성 타일 {stats['train']['pos_tiles']}"
          f" · 배경 {stats['train']['neg_tiles']} (×{a.repeat}) + RarePlanes {n_rp}")
    print(f"검증: 영상 {stats['val']['images']} · 항공기 {stats['val']['aircraft']} · 양성 타일 {stats['val']['pos_tiles']}"
          f" · 배경 {stats['val']['neg_tiles']}")
    if a.types or a.gt_typed:
        for sp_ in ("train", "val"):
            print(f"기종 {sp_}: " + ", ".join(f"{k} {v}" for k, v in sorted(type_n[sp_].items())))
        few = [t for t in (a.types or []) if type_n["train"][t] < 30]
        if few:
            print(f"주의: 학습 항공기 30대 미만 기종 {few} — 기종 분류 신뢰도 낮음")
    print(f"저장: {out}/data.yaml")


# ----------------------------------------------------------------- 학습 + 비교
def run_eval(root: Path, weights: Path, ids: list[str], gt: Path, name: str, tile: int, upscale: float = 1) -> str:
    det = HERE / "telepix_detect.py"
    subprocess.run([sys.executable, str(det), "detect", str(root), "--model", "yolo", "--weights", str(weights),
                    "--tile", str(tile), "--upscale", str(upscale), "--ids", *ids, "--run", name], check=True)
    subprocess.run([sys.executable, str(det), "eval", str(root), str(root / "_detect" / name), "--gt", str(gt)],
                   check=True, stdout=subprocess.DEVNULL)
    return (root / "_detect" / name / "eval.txt").read_text(encoding="utf-8")


def cmd_train(a):
    from ultralytics import YOLO
    data = a.data.expanduser().resolve()
    if not data.exists():
        raise SystemExit(f"{data} 가 없습니다. build 가 끝까지 됐는지(마지막에 '저장: …/data.yaml') 먼저 확인하세요.")
    m = YOLO(str(a.weights.expanduser()))
    m.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
            project=str(a.project.expanduser()), name=a.name, patience=a.patience, seed=0, exist_ok=True,
            lr0=a.lr0, warmup_epochs=1, freeze=a.freeze,
            fliplr=0.5, flipud=0.5, degrees=90, scale=0.3, mosaic=1.0, close_mosaic=5,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, plots=True)
    best = Path(m.trainer.best)
    print("\n최종 가중치:", best)
    r = YOLO(best).val(data=str(data), imgsz=a.imgsz, device=a.device, plots=False)
    print(f"텔레픽스 검증 타일  mAP50 {r.box.map50:.3f} · mAP50-95 {r.box.map:.3f} · 정밀도 {r.box.mp:.3f} · 재현율 {r.box.mr:.3f}")
    if a.root:
        root = a.root.expanduser().resolve()
        ids = [i for i in (data.parent / "val_ids.txt").read_text(encoding="utf-8").split() if i]
        if not ids:
            print("검증 영상이 없어 전후 비교를 건너뜁니다")
            return
        gt = data.parent / "gt"
        before = run_eval(root, a.weights.expanduser(), ids, gt, f"{a.name}_before", a.tile)
        bj = data.parent / "build.json"
        up = json.loads(bj.read_text(encoding="utf-8")).get("upscale", 1) if bj.exists() else 1
        after = run_eval(root, best, ids, gt, f"{a.name}_after", a.tile, up)
        txt = f"=== 기존 모델 ({a.weights}) ===\n{before}\n\n=== 추가 학습 모델 ({best}) ===\n{after}"
        print("\n" + txt)
        (Path(a.project).expanduser() / a.name / "compare.txt").write_text(txt, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(required=True)
    b = sp.add_parser("build", help="판정·정답 → YOLO 학습 데이터")
    b.add_argument("root", type=Path)
    b.add_argument("run_dir", type=Path, nargs="+", help="review/review.xlsx 가 있는 탐지 결과 폴더 (여러 개 가능)")
    b.add_argument("out", type=Path)
    b.add_argument("--val-dates", nargs="+", required=True,
                   help="검증용: 촬영일(YYYY-MM-DD), 지역(taetan = 그 지역 전체), 지역:촬영일(taetan:2023-09-07)")
    b.add_argument("--gt", type=Path, help="정답 점 폴더 (기본 <root>/_gt)")
    b.add_argument("--rp", type=Path, default=Path("~/datasets/rp_yolo_05m"), help="RarePlanes 0.5m 데이터 (rareplanes_prep.py build 결과)")
    b.add_argument("--rp-n", type=int, default=1500, help="섞을 RarePlanes 타일 수 (0 이면 안 섞음)")
    b.add_argument("--repeat", type=int, default=3, help="텔레픽스 학습 타일 반복 횟수")
    b.add_argument("--tile", type=int, default=640)
    b.add_argument("--pos-tiles", type=int, default=2, help="항공기 하나당 만드는 타일 수(위치를 흔들어서)")
    b.add_argument("--bg-per-image", type=int, default=10, help="영상당 무작위 배경 타일 수")
    b.add_argument("--box-m", type=float, default=15, help="정답 점을 박스로 바꿀 때 한 변(m). MiG-19 길이 12.5m")
    b.add_argument("--upscale", type=float, default=1, help="확대 입력 배수. 2 면 320화소 범위를 640으로 키워 학습 (탐지도 같은 값으로)")
    b.add_argument("--site-box-m", nargs="*", help="지역별 박스 크기, 예: taetan=19 (An-2 날개폭 18m)")
    b.add_argument("--site-weight", nargs="*", help="지역별 학습 타일 배수(항공기당 타일 수 × 배수), 예: taetan=3")
    b.add_argument("--auto-neg", type=Path, nargs="*", help="탐지 결과 폴더: 정답이 완전한 학습 영상에서 정답 점 없는 탐지를 오답 예시로 추가")
    b.add_argument("--auto-neg-thr", type=float, default=0.5, help="자동 오답으로 쓸 최소 점수")
    b.add_argument("--auto-neg-margin", type=float, default=6, help="박스 바깥으로 이만큼(px) 안에 정답 점이 있으면 오답으로 보지 않음")
    b.add_argument("--min-vis", type=float, default=0.4)
    b.add_argument("--types", nargs="*", help="기종 모드: 클래스로 쓸 기종, 예: fighter aircraft_an2 (정답 점의 cls). 목록 밖·미상은 제외")
    b.add_argument("--type-box-m", nargs="*", default=["fighter=15", "aircraft_an2=19", "transport_aircraft=35"],
                   help="기종별 박스 한 변(m). 전투기 길이 12~15m, An-2 날개폭 18m")
    b.add_argument("--site-default", nargs="*", default=["gwail=fighter", "taetan=aircraft_an2"],
                   help="기종 없는 정답 점의 지역 기본 기종")
    b.add_argument("--gt-typed", action="store_true",
                   help="v7: 단일 클래스이되 판정표 박스 대신 기종 확인된 정답 점만 사용 (기종별 박스 크기, 헬기는 오답 예시)")
    b.add_argument("--type-weight", nargs="*", default=["aircraft_an2=3"],
                   help="--gt-typed: 기종별 학습 타일 배수 (An-2 놓침 보강)")
    b.add_argument("--no-heli-neg", dest="heli_neg", action="store_false", help="--gt-typed: 헬기를 오답 예시로 쓰지 않음")
    b.add_argument("--heli-box-m", type=float, default=16, help="헬기 오답 박스 한 변(m)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=cmd_build)
    t = sp.add_parser("train", help="미세조정 + 전후 비교")
    t.add_argument("data", type=Path)
    t.add_argument("--weights", type=Path, default=Path("~/models/rareplanes/rp_y11s/weights/best.pt"))
    t.add_argument("--root", type=Path, help="지정하면 검증 날짜 영상으로 기존·새 모델을 탐지·평가해 비교")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr0", type=float, default=0.002)
    t.add_argument("--freeze", type=int, default=0, help="앞쪽 층 고정 개수 (데이터가 아주 적으면 10)")
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--device", default="0")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--tile", type=int, default=640, help="비교 평가 때 탐지 타일")
    t.add_argument("--project", type=Path, default=Path("~/models/telepix"))
    t.add_argument("--name", default="ft_v1")
    t.set_defaults(func=cmd_train)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
