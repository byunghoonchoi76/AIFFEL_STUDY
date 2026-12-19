"""RarePlanes(실제 WorldView-3 영상) → 텔레픽스와 같은 0.5m 격자의 YOLO 학습 데이터.

  python rareplanes_prep.py download ~/datasets/rareplanes            # 약 3.8GB (train 2.4 + test 1.4)
  python rareplanes_prep.py build ~/datasets/rareplanes ~/datasets/rp_yolo_05m

출처: RarePlanes (CosmiQ Works / In-Q-Tel, 미국), CC BY-SA 4.0, AWS Open Data  s3://rareplanes-public
- 원본 장면(PS-RGB COG, EPSG:4326, 약 0.3m)을 장면 중심의 UTM 으로 재투영하며 0.5m 로 평균 축소
- 장면마다 가우시안 흐림(기본 σ 0.3~1.1화소)을 무작위로 넣어 SkySat 실제 gsd 0.6~0.9m 화질에 맞춤
- 640화소 타일, 항공기 있는 타일 + 항공기가 전혀 걸치지 않은 배경 타일(기본 양성의 0.5배)
- 클래스: 0 aircraft (용도 라벨은 labels_meta.csv 에 함께 저장 — 나중에 전투기 구분 실험용)
- train 장면 → train, test 장면 → val (RarePlanes 공식 분할)"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

BUCKET = "https://rareplanes-public.s3.us-west-2.amazonaws.com/real/tarballs"
FILES = {
    "train": ["train/RarePlanes_train_PS-RGB_cog.tar.gz", "train/RarePlanes_train_geojson_aircraft.tar.gz"],
    "test": ["test/RarePlanes_test_PS-RGB_cog.tar.gz", "test/RarePlanes_test_geojson_aircraft.tar.gz"],
}


# ----------------------------------------------------------------- download
def fetch(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        print("있음:", dst.name)
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{dst.name} {done / 1e9:.2f}/{total / 1e9:.2f} GB", end="", flush=True)
    tmp.rename(dst)
    print()


def safe_extract(tgz: Path, out: Path):
    out = out.resolve()
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            p = (out / m.name).resolve()
            if not str(p).startswith(str(out)) or m.issym() or m.islnk():
                raise SystemExit(f"압축 파일 경로 이상: {m.name}")
        t.extractall(out)


def cmd_download(a):
    root = a.root.expanduser()
    for split, fs in FILES.items():
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        for f in fs:
            tgz = root / "_tar" / Path(f).name
            tgz.parent.mkdir(parents=True, exist_ok=True)
            fetch(f"{BUCKET}/{f}", tgz)
            print("압축 풀기:", tgz.name)
            safe_extract(tgz, d)
    for split in FILES:
        n_tif = len(list((root / split).rglob("*.tif")))
        n_gj = len(list((root / split).rglob("*.geojson")))
        print(f"{split}: 장면 {n_tif}개, 라벨 {n_gj}개")
    print("압축 원본은 지워도 됩니다:", root / "_tar")


# ----------------------------------------------------------------- build
def scene_pairs(split_dir: Path):
    gj = {p.stem: p for p in split_dir.rglob("*.geojson")}
    for tif in sorted(split_dir.rglob("*.tif")):
        if tif.stem in gj:
            yield tif, gj[tif.stem]


def utm_of(lon: float, lat: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def process_scene(tif: Path, gj: Path, a, rng: random.Random):
    import rasterio
    from PIL import Image, ImageFilter
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import calculate_default_transform, transform_geom

    with rasterio.open(tif) as ds:
        b = ds.bounds
        dst = utm_of((b.left + b.right) / 2, (b.top + b.bottom) / 2)
        t, w, h = calculate_default_transform(ds.crs, dst, ds.width, ds.height, *b, resolution=a.gsd)
        with WarpedVRT(ds, crs=dst, transform=t, width=w, height=h, resampling=Resampling.average, nodata=0) as v:
            arr = v.read([1, 2, 3])
    valid = arr.max(0) > 0
    sigma = rng.uniform(a.blur_min, a.blur_max)
    if sigma > 0.05:
        arr = np.stack([np.asarray(Image.fromarray(c).filter(ImageFilter.GaussianBlur(sigma))) for c in arr])
        arr[:, ~valid] = 0
    img = arr.transpose(1, 2, 0)

    inv = ~t
    boxes = []
    for f in json.loads(gj.read_text(encoding="utf-8"))["features"]:
        g = f.get("geometry")
        if not g:
            continue
        gg = transform_geom("EPSG:4326", dst, g)
        rings = gg["coordinates"] if gg["type"] == "Polygon" else [r for p in gg["coordinates"] for r in p]
        pts = [inv * (x, y) for r in rings for x, y in r]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        p = f.get("properties") or {}
        boxes.append((min(xs), min(ys), max(xs), max(ys), p.get("role", ""), p.get("wingspan", "")))
    return img, valid, boxes, sigma


def tile_boxes(boxes, x0, y0, size, min_vis, min_px):
    keep, touch = [], False
    for bx0, by0, bx1, by1, role, ws in boxes:
        ix0, iy0, ix1, iy1 = max(bx0, x0), max(by0, y0), min(bx1, x0 + size), min(by1, y0 + size)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        touch = True
        vis = (ix1 - ix0) * (iy1 - iy0) / max((bx1 - bx0) * (by1 - by0), 1e-6)
        if vis >= min_vis and max(ix1 - ix0, iy1 - iy0) >= min_px:
            keep.append((ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0, role, ws))
    return keep, touch


def cmd_build(a):
    from PIL import Image
    src, out = a.src.expanduser(), a.out.expanduser()
    if out.exists() and a.overwrite:
        shutil.rmtree(out)
    rng = random.Random(a.seed)
    meta_rows, stats = [], {}
    for split, ysplit in (("train", "train"), ("test", "val")):
        (out / "images" / ysplit).mkdir(parents=True, exist_ok=True)
        (out / "labels" / ysplit).mkdir(parents=True, exist_ok=True)
        pairs = list(scene_pairs(src / split))
        if a.limit:
            pairs = pairs[: a.limit]
        n_pos = n_neg = n_box = 0
        for k, (tif, gj) in enumerate(pairs, 1):
            img, valid, boxes, sigma = process_scene(tif, gj, a, rng)
            H, W = valid.shape
            step = a.tile - a.overlap
            pos, neg = [], []
            for y0 in range(0, max(H - a.overlap, 1), step):
                for x0 in range(0, max(W - a.overlap, 1), step):
                    if valid[y0:y0 + a.tile, x0:x0 + a.tile].mean() < 0.5:
                        continue
                    keep, touch = tile_boxes(boxes, x0, y0, a.tile, a.min_vis, a.min_px)
                    if keep:
                        pos.append((x0, y0, keep))
                    elif not touch:
                        neg.append((x0, y0, []))
            rng.shuffle(neg)
            neg = neg[: int(round(len(pos) * a.neg_ratio))] if pos else neg[: a.neg_per_empty_scene]
            for x0, y0, keep in pos + neg:
                name = f"{tif.stem}_{x0}_{y0}"
                t = np.zeros((a.tile, a.tile, 3), "uint8")
                crop = img[y0:y0 + a.tile, x0:x0 + a.tile]
                t[:crop.shape[0], :crop.shape[1]] = crop
                Image.fromarray(t).save(out / "images" / ysplit / f"{name}.jpg", quality=92)
                with (out / "labels" / ysplit / f"{name}.txt").open("w") as f:
                    for bx0, by0, bx1, by1, role, ws in keep:
                        f.write(f"0 {(bx0 + bx1) / 2 / a.tile:.6f} {(by0 + by1) / 2 / a.tile:.6f} "
                                f"{(bx1 - bx0) / a.tile:.6f} {(by1 - by0) / a.tile:.6f}\n")
                        meta_rows.append({"split": ysplit, "image": name, "role": role, "wingspan_m": ws,
                                          "w_px": round(bx1 - bx0, 1), "h_px": round(by1 - by0, 1)})
                n_box += len(keep)
            n_pos += len(pos)
            n_neg += len(neg)
            print(f"\r[{split} {k}/{len(pairs)}] 양성 타일 {n_pos} · 배경 {n_neg} · 항공기 {n_box}  (σ={sigma:.2f})",
                  end="", flush=True)
        print()
        stats[ysplit] = {"scenes": len(pairs), "pos_tiles": n_pos, "neg_tiles": n_neg, "boxes": n_box}
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: aircraft\n", encoding="utf-8")
    with (out / "labels_meta.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "image", "role", "wingspan_m", "w_px", "h_px"])
        w.writeheader()
        w.writerows(meta_rows)
    (out / "build.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items() if k != "func"} | {"stats": stats},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out / "data.yaml", json.dumps(stats, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(required=True)
    d = sp.add_parser("download")
    d.add_argument("root", type=Path)
    d.set_defaults(func=cmd_download)
    b = sp.add_parser("build")
    b.add_argument("src", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--gsd", type=float, default=0.5, help="목표 화소 크기(m) — 텔레픽스 0.5m")
    b.add_argument("--blur-min", type=float, default=0.3)
    b.add_argument("--blur-max", type=float, default=1.1)
    b.add_argument("--tile", type=int, default=640)
    b.add_argument("--overlap", type=int, default=128)
    b.add_argument("--neg-ratio", type=float, default=0.5, help="양성 타일 대비 배경 타일 비율")
    b.add_argument("--neg-per-empty-scene", type=int, default=4)
    b.add_argument("--min-vis", type=float, default=0.4, help="타일 경계에 잘린 항공기를 남길 최소 노출 비율")
    b.add_argument("--min-px", type=float, default=4)
    b.add_argument("--limit", type=int, help="장면 수 제한(시험용)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=cmd_build)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
