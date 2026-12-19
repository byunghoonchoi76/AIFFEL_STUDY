"""텔레픽스 영상 객체 탐지 실험 — 1단계(학습 없는 탐지) + 평가.

탐지 (MS-C931, GPU)
  python telepix_detect.py detect ~/imagery_telepix --model owlv2 --sites sagot goampo gwail
  python telepix_detect.py detect ~/imagery_telepix --model sam3  --sites gwail
  python telepix_detect.py detect ~/imagery_telepix --model yolo --weights ~/models/rareplanes/rp_y11s/weights/best.pt --tile 640
    → ~/imagery_telepix/_detect/<run>/detections.csv, detections.geojson(QGIS로 열어 확인), run.json

평가 (분석관 정답 필요)
  python telepix_detect.py eval ~/imagery_telepix ~/imagery_telepix/_detect/<run>
    → 클래스별 AP50 · 정밀도·재현율 · 영상별 수량 오차(MAE), eval.txt / eval_images.csv

정답(_gt) 만드는 법 — QGIS
  - 영상 한 장당 점 레이어 하나. 표적 하나에 점 하나. 속성 필드 cls = aircraft 또는 vessel
    (fighter·patrol_boat 등 시스템 코드, 항공기·선박 한글도 인식)
  - 내보내기: 레이어 우클릭 → 내보내기 → 객체를 다른 이름으로 저장 → GeoJSON, 좌표계 EPSG:4326,
    파일명 <영상ID>.geojson, 저장 위치 ~/imagery_telepix/_gt/
  - 영상 일부만 판독했다면 판독한 범위를 폴리곤 레이어로 그려 <영상ID>_aoi.geojson 으로 저장
    (없으면 영상 전체를 판독한 것으로 간주). 표적이 하나도 없으면 점 없는 파일 + aoi 로 '0대'를 표시.

탐지는 점이 박스 안에 들어오면 맞힌 것으로 본다(점 정답 기준). 학습용 박스 정답은 3단계에서 만든다.
영상·타일·결과는 모두 ~/imagery_telepix 아래(레포 밖)에만 저장된다."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROMPTS = {"aircraft": ["airplane", "fighter jet"], "vessel": ["ship", "boat"]}
CLS_ALIAS = {
    "aircraft": "aircraft", "항공기": "aircraft", "fighter": "aircraft", "bomber": "aircraft",
    "transport_aircraft": "aircraft", "aircraft_an2": "aircraft", "helicopter": "aircraft",
    "vessel": "vessel", "선박": "vessel", "함정": "vessel", "patrol_boat": "vessel", "fast_attack_craft": "vessel",
    "missile_boat": "vessel", "landing_craft": "vessel", "hovercraft": "vessel", "submarine": "vessel",
    "semi_submersible": "vessel", "support_ship": "vessel",
}


# ----------------------------------------------------------------- 영상 목록
def load_images(root: Path, sites=None, ids=None, all_images=False) -> list[dict]:
    rows = list(csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig")))
    target = None
    x = root / "_inventory" / "판독입력.xlsx"
    if x.exists() and not all_images:
        from openpyxl import load_workbook
        target = {str(r[0]).strip() for r in load_workbook(x, read_only=True)["영상목록"].iter_rows(min_row=2, values_only=True)
                  if r[0] and r[8] == "Y"}
    out = []
    for r in rows:
        if not r.get("tif"):
            continue
        if sites and r["site"] not in sites:
            continue
        if ids and r["id"] not in ids:
            continue
        if target is not None and not ids and r["id"] not in target:
            continue
        r["tif_path"] = root / r["tif"]
        out.append(r)
    return sorted(out, key=lambda r: (r["site"], r["acquired"]))


# ----------------------------------------------------------------- 타일
def stretch_params(ds) -> tuple[list[int], np.ndarray, np.ndarray]:
    bands = [3, 2, 1] if ds.count >= 3 else [1, 1, 1]
    desc = [d or "" for d in ds.descriptions]
    if ds.count >= 3 and desc and desc[0].lower().startswith("red"):
        bands = [1, 2, 3]
    s = max(ds.width, ds.height) / 2048
    h, w = max(1, int(ds.height / max(s, 1))), max(1, int(ds.width / max(s, 1)))
    a = ds.read(bands, out_shape=(3, h, w)).astype("float32")
    valid = a.max(0) > 0
    lo = np.array([np.percentile(b[valid], 2) if valid.any() else 0 for b in a], "float32")
    hi = np.array([np.percentile(b[valid], 98) if valid.any() else 1 for b in a], "float32")
    return bands, lo, np.maximum(hi, lo + 1)


def tiles(ds, size: int, overlap: int):
    from rasterio.windows import Window
    bands, lo, hi = stretch_params(ds)
    step = size - overlap
    for r0 in range(0, max(ds.height - overlap, 1), step):
        for c0 in range(0, max(ds.width - overlap, 1), step):
            w, h = min(size, ds.width - c0), min(size, ds.height - r0)
            a = ds.read(bands, window=Window(c0, r0, w, h)).astype("float32")
            valid = a.max(0) > 0
            if valid.mean() < 0.1:
                continue
            rgb = ((a - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1)
            rgb = (rgb * 255).astype("uint8").transpose(1, 2, 0)
            rgb[~valid] = 0
            if w < size or h < size:                       # 가장자리 타일은 정사각형으로 채움
                pad = np.zeros((size, size, 3), "uint8")
                pad[:h, :w] = rgb
                rgb = pad
            yield c0, r0, rgb


# ----------------------------------------------------------------- 탐지기
class OWLv2:
    def __init__(self, name="google/owlv2-base-patch16-ensemble", device=None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name).to(self.dev).eval()
        self.labels = [(c, p) for c, ps in PROMPTS.items() for p in ps]

    def __call__(self, imgs: list[np.ndarray], thr: float):
        from PIL import Image
        torch = self.torch
        texts = [[p for _, p in self.labels]] * len(imgs)
        pil = [Image.fromarray(i) for i in imgs]
        inp = self.proc(text=texts, images=pil, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            out = self.model(**inp)
        ts = torch.tensor([[i.shape[0], i.shape[1]] for i in imgs], device=self.dev)
        pp = getattr(self.proc, "post_process_grounded_object_detection", None) or self.proc.post_process_object_detection
        res = pp(outputs=out, threshold=thr, target_sizes=ts)
        dets = []
        for r in res:
            d = []
            for b, s, l in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist()):
                d.append((self.labels[int(l)][0], float(s), b))
            dets.append(d)
        return dets


class YOLODet:
    """RarePlanes 등으로 학습한 Ultralytics YOLO 가중치 (rareplanes_train.py)."""
    def __init__(self, weights: Path, device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(Path(weights).expanduser()))
        self.dev = device
        self.names = {int(k): CLS_ALIAS.get(str(v), str(v)) for k, v in self.model.names.items()}

    def __call__(self, imgs: list[np.ndarray], thr: float):
        res = self.model.predict([i[..., ::-1].copy() for i in imgs], conf=thr, imgsz=imgs[0].shape[0],
                                 device=self.dev, verbose=False)          # numpy 입력은 BGR
        dets = []
        for r in res:
            b = r.boxes
            dets.append([(self.names[int(c)], float(s), xy) for xy, s, c in
                         zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())])
        return dets


class SAM3:
    """transformers 의 SAM3 (facebook/sam3, Hugging Face 승인 필요). 텍스트 프롬프트 → 객체 마스크·박스."""
    def __init__(self, name="facebook/sam3", device=None):
        import torch
        try:
            from transformers import Sam3Model, Sam3Processor
        except ImportError as e:
            raise SystemExit("SAM3 를 쓰려면 최신 transformers 가 필요합니다: pip install -U transformers") from e
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = Sam3Processor.from_pretrained(name)
        self.model = Sam3Model.from_pretrained(name).to(self.dev).eval()

    def __call__(self, imgs: list[np.ndarray], thr: float):
        from PIL import Image
        torch = self.torch
        dets = []
        for img in imgs:
            d = []
            for cls, ps in PROMPTS.items():
                inp = self.proc(images=Image.fromarray(img), text=ps[0], return_tensors="pt").to(self.dev)
                with torch.no_grad():
                    out = self.model(**inp)
                r = self.proc.post_process_instance_segmentation(
                    out, threshold=thr, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist())[0]
                for b, s in zip(r["boxes"].tolist(), r["scores"].tolist()):
                    d.append((cls, float(s), b))
            dets.append(d)
        return dets


# ----------------------------------------------------------------- 후처리
def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        o = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][o < iou]
    return keep


def merge(dets: list[tuple], iou: float, min_px: float, max_px: float) -> list[tuple]:
    """타일 겹침·프롬프트 중복 제거(클래스별 NMS) + 크기 필터."""
    out = []
    by = defaultdict(list)
    for d in dets:
        x0, y0, x1, y1 = d[2]
        side = max(x1 - x0, y1 - y0)
        if min_px <= side <= max_px:
            by[d[0]].append(d)
    for cls, ds_ in by.items():
        b = np.array([d[2] for d in ds_], "float32")
        s = np.array([d[1] for d in ds_], "float32")
        out += [ds_[i] for i in nms(b, s, iou)]
    return out


def to_lonlat(ds, xs, ys):
    from rasterio.warp import transform
    mx, my = zip(*[ds.transform * (x, y) for x, y in zip(xs, ys)]) if len(xs) else ((), ())
    if not len(xs):
        return [], []
    return transform(ds.crs, "EPSG:4326", list(mx), list(my))


# ----------------------------------------------------------------- detect
def cmd_detect(a):
    import rasterio
    root = a.root.expanduser().resolve()
    imgs = load_images(root, a.sites, a.ids, a.all_images)
    if not imgs:
        raise SystemExit("대상 영상이 없습니다 (--sites / --ids 확인)")
    run = a.run or f"{a.model}_t{a.tile}_{time.strftime('%m%d_%H%M')}"
    out = root / "_detect" / run
    out.mkdir(parents=True, exist_ok=True)
    if a.model == "yolo":
        if not a.weights:
            raise SystemExit("--model yolo 에는 --weights <best.pt> 가 필요합니다")
        det = YOLODet(a.weights, device=a.device)
    else:
        det = OWLv2(device=a.device) if a.model == "owlv2" else SAM3(device=a.device)
    min_px, max_px = a.min_m / 0.5, a.max_m / 0.5            # 0.5m 화소 기준
    aoi_polys = polys_of(read_geojson(a.aoi.expanduser())) if a.aoi else []
    rows, feats = [], []
    t0 = time.time()
    for k, im in enumerate(imgs, 1):
        with rasterio.open(im["tif_path"]) as ds:
            raw, batch, pos = [], [], []
            n_tile = 0
            for c0, r0, rgb in tiles(ds, a.tile, a.overlap):
                batch.append(rgb)
                pos.append((c0, r0))
                n_tile += 1
                if len(batch) == a.batch:
                    for (c, r), dd in zip(pos, det(batch, a.thr)):
                        raw += [(cl, s, [b[0] + c, b[1] + r, b[2] + c, b[3] + r]) for cl, s, b in dd]
                    batch, pos = [], []
            if batch:
                for (c, r), dd in zip(pos, det(batch, a.thr)):
                    raw += [(cl, s, [b[0] + c, b[1] + r, b[2] + c, b[3] + r]) for cl, s, b in dd]
            kept = merge(raw, a.iou, min_px, max_px)
            if aoi_polys:                                   # 관심 시설 범위(비행장·항만) 안만 남김
                px = [lonlat_to_px(ds, [q[0] for q in poly], [q[1] for q in poly]) for poly in aoi_polys]
                kept = [k_ for k_ in kept if any(in_poly((k_[2][0] + k_[2][2]) / 2, (k_[2][1] + k_[2][3]) / 2, pp) for pp in px)]
            for cl, s, (x0, y0, x1, y1) in kept:
                lon, lat = to_lonlat(ds, [x0, x1, x1, x0, (x0 + x1) / 2], [y0, y0, y1, y1, (y0 + y1) / 2])
                rows.append({"image_id": im["id"], "site": im["site"], "acquired": im["acquired"], "cls": cl,
                             "score": round(s, 4), "x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1),
                             "y1": round(y1, 1), "lon": round(lon[4], 6), "lat": round(lat[4], 6)})
                ring = [[round(lon[i], 7), round(lat[i], 7)] for i in (0, 1, 2, 3, 0)]
                feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                              "properties": {"image_id": im["id"], "cls": cl, "score": round(s, 3)}})
        n = defaultdict(int)
        for cl, s, _ in kept:
            if s >= a.report_thr:
                n[cl] += 1
        print(f"[{k}/{len(imgs)}] {im['site']} {im['acquired'][:10]}  타일 {n_tile}  후보 {len(raw)} → {len(kept)}  "
              f"(점수≥{a.report_thr}: " + ", ".join(f"{c} {v}" for c, v in sorted(n.items())) + f")  {time.time()-t0:.0f}s")
    keys = ["image_id", "site", "acquired", "cls", "score", "x0", "y0", "x1", "y1", "lon", "lat"]
    with (out / "detections.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "detections.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items() if k != "func"} |
                                             {"images": len(imgs), "seconds": round(time.time() - t0)},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out}/detections.csv, detections.geojson")


# ----------------------------------------------------------------- eval
def read_geojson(p: Path):
    g = json.loads(p.read_text(encoding="utf-8"))
    return g.get("features", [g]) if g.get("type") != "Feature" else [g]


def in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def lonlat_to_px(ds, lons, lats):
    from rasterio.warp import transform
    if not len(lons):
        return []
    xs, ys = transform("EPSG:4326", ds.crs, list(lons), list(lats))
    inv = ~ds.transform
    return [inv * (x, y) for x, y in zip(xs, ys)]


def polys_of(feats):
    out = []
    for f in feats:
        g = f["geometry"]
        if g["type"] == "Polygon":
            out.append(g["coordinates"][0])
        elif g["type"] == "MultiPolygon":
            out += [p[0] for p in g["coordinates"]]
    return out


def ap_of(scores_tp: list[tuple[float, int]], npos: int) -> float:
    if not npos:
        return float("nan")
    st = sorted(scores_tp, key=lambda t: -t[0])
    tp = np.cumsum([t[1] for t in st])
    fp = np.cumsum([1 - t[1] for t in st])
    rec = tp / npos
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def cmd_eval(a):
    import rasterio
    root = a.root.expanduser().resolve()
    run = a.run_dir.expanduser().resolve()
    gt_dir = (a.gt or root / "_gt").expanduser().resolve()
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig"))}
    dets = defaultdict(list)
    for r in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")):
        dets[r["image_id"]].append(r)

    files = sorted(p for p in gt_dir.glob("*.geojson") if not p.stem.endswith("_aoi"))
    if not files:
        raise SystemExit(f"정답 파일이 없습니다: {gt_dir}/<영상ID>.geojson")
    per_cls = defaultdict(lambda: {"st": [], "npos": 0})
    img_rows = []
    thrs = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    counts = defaultdict(lambda: defaultdict(list))        # cls → thr → [(pred, gt)]
    for p in files:
        iid = next((i for i in inv if p.stem == i or p.stem.startswith(i)), None)
        if not iid:
            print(f"건너뜀(영상ID 불일치): {p.name}")
            continue
        with rasterio.open(root / inv[iid]["tif"]) as ds:
            feats = read_geojson(p)
            pts = [(f["geometry"]["coordinates"][:2], CLS_ALIAS.get(str((f.get("properties") or {}).get("cls") or a.default_cls).strip(), None))
                   for f in feats if f.get("geometry") and f["geometry"]["type"] == "Point"]
            unknown = [c for _, c in pts if c is None]
            if unknown:
                print(f"주의: {p.name} 에 cls 를 알 수 없는 점 {len(unknown)}개 — 제외")
            pts = [(xy, c) for xy, c in pts if c]
            pxy = lonlat_to_px(ds, [xy[0] for xy, _ in pts], [xy[1] for xy, _ in pts])
            aoi_p = p.with_name(p.stem + "_aoi.geojson")
            aoi = []
            for poly in polys_of(read_geojson(aoi_p)) if aoi_p.exists() else []:
                aoi.append(lonlat_to_px(ds, [q[0] for q in poly], [q[1] for q in poly]))
        gts = [(x, y, c) for (x, y), (_, c) in zip(pxy, pts)]
        inside = (lambda x, y: any(in_poly(x, y, poly) for poly in aoi)) if aoi else (lambda x, y: True)
        dd = []
        for r in dets.get(iid, []):
            x0, y0, x1, y1 = (float(r[k]) for k in ("x0", "y0", "x1", "y1"))
            if inside((x0 + x1) / 2, (y0 + y1) / 2):
                dd.append((r["cls"], float(r["score"]), x0, y0, x1, y1))
        for cls in PROMPTS:
            g = [(x, y) for x, y, c in gts if c == cls]
            d = sorted([t for t in dd if t[0] == cls], key=lambda t: -t[1])
            used = [False] * len(g)
            m = a.margin
            for _, s, x0, y0, x1, y1 in d:
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                best, bi = None, -1
                for i, (gx, gy) in enumerate(g):
                    if not used[i] and x0 - m <= gx <= x1 + m and y0 - m <= gy <= y1 + m:
                        dist = (gx - cx) ** 2 + (gy - cy) ** 2
                        if best is None or dist < best:
                            best, bi = dist, i
                if bi >= 0:
                    used[bi] = True
                per_cls[cls]["st"].append((s, int(bi >= 0)))
            per_cls[cls]["npos"] += len(g)
            for t in thrs:
                counts[cls][t].append((sum(1 for x in d if x[1] >= t), len(g)))
            img_rows.append({"image_id": iid, "site": inv[iid]["site"], "acquired": inv[iid]["acquired"][:10],
                             "cls": cls, "gt": len(g), **{f"pred@{t}": sum(1 for x in d if x[1] >= t) for t in (0.1, 0.2, 0.3, 0.5)}})

    lines = [f"평가: {run.name}  ·  정답 영상 {len({r['image_id'] for r in img_rows})}장  ·  매칭: 점이 박스(+{a.margin}px) 안"]
    for cls, v in per_cls.items():
        if not v["npos"] and not v["st"]:
            continue
        ap = ap_of(v["st"], v["npos"])
        best_f1 = max(((2 * tp * 1.0 / max(tp + fp + v["npos"], 1), t, tp, fp) for t in thrs
                       for tp, fp in [(sum(1 for s, k in v["st"] if s >= t and k), sum(1 for s, k in v["st"] if s >= t and not k))]),
                      default=(0, 0, 0, 0))
        f1, t, tp, fp = best_f1
        maes = {t_: np.mean([abs(p_ - g_) for p_, g_ in counts[cls][t_]]) for t_ in thrs if counts[cls][t_]}
        tm = min(maes, key=maes.get) if maes else None
        lines.append(f"\n[{cls}] 정답 {v['npos']}개 · AP50(점 기준) {ap:.3f}")
        lines.append(f"  최고 F1 {f1:.3f} @점수 {t}  (정밀도 {tp/max(tp+fp,1):.2f}, 재현율 {tp/max(v['npos'],1):.2f})")
        if tm is not None:
            lines.append(f"  영상별 수량 오차 최소 MAE {maes[tm]:.2f}대 @점수 {tm}   (참고: @0.3 → {maes.get(0.3, float('nan')):.2f}대)")
    txt = "\n".join(lines)
    print(txt)
    (run / "eval.txt").write_text(txt, encoding="utf-8")
    if img_rows:
        with (run / "eval_images.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(img_rows[0]))
            w.writeheader()
            w.writerows(img_rows)
    print(f"\n저장: {run}/eval.txt, eval_images.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(required=True)
    d = sp.add_parser("detect", help="학습 없는 탐지")
    d.add_argument("root", type=Path)
    d.add_argument("--model", choices=["owlv2", "sam3", "yolo"], default="owlv2")
    d.add_argument("--weights", type=Path, help="--model yolo 가중치 (예: ~/models/rareplanes/rp_y11s/weights/best.pt)")
    d.add_argument("--sites", nargs="*", help="예: sagot goampo gwail")
    d.add_argument("--ids", nargs="*", help="영상ID 직접 지정")
    d.add_argument("--all-images", action="store_true", help="판독대상 N 영상도 포함")
    d.add_argument("--tile", type=int, default=480, help="타일 화소 (작을수록 확대 효과, 소형 표적에 유리)")
    d.add_argument("--overlap", type=int, default=96)
    d.add_argument("--batch", type=int, default=8)
    d.add_argument("--thr", type=float, default=0.05, help="저장할 최소 점수 (평가에서 구간별로 다시 자름)")
    d.add_argument("--report-thr", type=float, default=0.3, help="화면 요약에 쓸 점수")
    d.add_argument("--iou", type=float, default=0.4)
    d.add_argument("--min-m", type=float, default=4, help="최소 크기(m)")
    d.add_argument("--max-m", type=float, default=150, help="최대 크기(m)")
    d.add_argument("--aoi", type=Path, help="관심 시설 범위 폴리곤 GeoJSON(EPSG:4326). 안쪽 탐지만 남김")
    d.add_argument("--device")
    d.add_argument("--run", help="결과 폴더 이름")
    d.set_defaults(func=cmd_detect)
    e = sp.add_parser("eval", help="정답 대비 평가")
    e.add_argument("root", type=Path)
    e.add_argument("run_dir", type=Path)
    e.add_argument("--gt", type=Path, help="정답 폴더 (기본 <root>/_gt)")
    e.add_argument("--default-cls", default="", help="cls 필드가 빈 점에 줄 클래스 (aircraft/vessel)")
    e.add_argument("--margin", type=float, default=2, help="점-박스 매칭 여유(화소)")
    e.set_defaults(func=cmd_eval)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
