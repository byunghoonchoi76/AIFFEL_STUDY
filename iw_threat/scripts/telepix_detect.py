"""텔레픽스 영상 객체 탐지 실험 — 1단계(학습 없는 탐지) + 평가.

탐지 (MS-C931, GPU)
  python telepix_detect.py detect ~/imagery_telepix --model owlv2 --sites sagot goampo gwail
  python telepix_detect.py detect ~/imagery_telepix --model sam3  --sites gwail
  python telepix_detect.py detect ~/imagery_telepix --model yolo --weights ~/models/rareplanes/rp_y11s/weights/best.pt --tile 640
    → ~/imagery_telepix/_detect/<run>/detections.csv, detections.geojson(QGIS로 열어 확인), run.json

확인 (탐지 결과를 칩으로 모아 O/X 판정)
  python telepix_detect.py review ~/imagery_telepix ~/imagery_telepix/_detect/<run> --thr 0.2
  python telepix_detect.py tally  ~/imagery_telepix ~/imagery_telepix/_detect/<run>    # 판정 후 집계
  → 판정 결과로 추가 학습: telepix_finetune.py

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
    "transport_aircraft": "aircraft", "aircraft_an2": "aircraft", "unknown": "aircraft",
    "helicopter": "helicopter",   # 헬기는 고정익 탐지 정답에서 제외 (분석관 판독 원칙)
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
        # 기종 모델(fighter/aircraft_an2…)이면 원래 이름을 기종(type)으로 남김. 단일 'aircraft' 모델은 빈 값
        self.types = {int(k): (str(v) if str(v) in CLS_ALIAS and str(v) not in ("aircraft", "vessel") else "")
                      for k, v in self.model.names.items()}

    def __call__(self, imgs: list[np.ndarray], thr: float):
        res = self.model.predict([i[..., ::-1].copy() for i in imgs], conf=thr, imgsz=imgs[0].shape[0],
                                 device=self.dev, verbose=False)          # numpy 입력은 BGR
        dets = []
        for r in res:
            b = r.boxes
            dets.append([(self.names[int(c)], float(s), xy, self.types[int(c)]) for xy, s, c in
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
    from PIL import Image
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
    site_iou = {}
    for kv in a.site_iou or []:
        k_, v_ = kv.split("=")
        site_iou[k_] = float(v_)
    rows, feats = [], []
    t0 = time.time()
    for k, im in enumerate(imgs, 1):
        with rasterio.open(im["tif_path"]) as ds:
            raw, batch, pos = [], [], []
            n_tile = 0
            up = a.upscale
            src = int(round(a.tile / up))                  # 원본에서 잘라낼 범위. 확대 입력이면 tile 보다 작다

            def flush():
                for (c, r), dd in zip(pos, det(batch, a.thr)):
                    raw.extend((cl, s, [b[0] / up + c, b[1] / up + r, b[2] / up + c, b[3] / up + r], *rest)
                               for cl, s, b, *rest in dd)

            for c0, r0, rgb in tiles(ds, src, int(round(a.overlap / up))):
                if src != a.tile:
                    rgb = np.asarray(Image.fromarray(rgb).resize((a.tile, a.tile), Image.BICUBIC))
                batch.append(rgb)
                pos.append((c0, r0))
                n_tile += 1
                if len(batch) == a.batch:
                    flush()
                    batch, pos = [], []
            if batch:
                flush()
            iou = site_iou.get(im["site"], a.iou)
            kept = merge(raw, iou, min_px, max_px)
            if aoi_polys:                                   # 관심 시설 범위(비행장·항만) 안만 남김
                px = [lonlat_to_px(ds, [q[0] for q in poly], [q[1] for q in poly]) for poly in aoi_polys]
                kept = [k_ for k_ in kept if any(in_poly((k_[2][0] + k_[2][2]) / 2, (k_[2][1] + k_[2][3]) / 2, pp) for pp in px)]
            for cl, s, (x0, y0, x1, y1), *rest in kept:
                lon, lat = to_lonlat(ds, [x0, x1, x1, x0, (x0 + x1) / 2], [y0, y0, y1, y1, (y0 + y1) / 2])
                rows.append({"image_id": im["id"], "site": im["site"], "acquired": im["acquired"], "cls": cl,
                             "score": round(s, 4), "x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1),
                             "y1": round(y1, 1), "lon": round(lon[4], 6), "lat": round(lat[4], 6),
                             "type": rest[0] if rest else ""})
                ring = [[round(lon[i], 7), round(lat[i], 7)] for i in (0, 1, 2, 3, 0)]
                feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                              "properties": {"image_id": im["id"], "cls": cl, "type": rest[0] if rest else "", "score": round(s, 3)}})
        n = defaultdict(int)
        for cl, s, _, *rest in kept:
            if s >= a.report_thr:
                n[(rest[0] if rest and rest[0] else cl)] += 1
        print(f"[{k}/{len(imgs)}] {im['site']} {im['acquired'][:10]}  타일 {n_tile}  후보 {len(raw)} → {len(kept)}  "
              f"(점수≥{a.report_thr}: " + ", ".join(f"{c} {v}" for c, v in sorted(n.items())) + f")  NMS {iou}  {time.time()-t0:.0f}s")
    keys = ["image_id", "site", "acquired", "cls", "score", "x0", "y0", "x1", "y1", "lon", "lat", "type"]
    with (out / "detections.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "detections.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items() if k != "func"} |
                                             {"images": len(imgs), "image_ids": [im["id"] for im in imgs],
                                              "seconds": round(time.time() - t0)},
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
    # 이 탐지에서 돌린 영상만 평가 (다른 지역 정답을 '놓침'으로 세지 않도록)
    rj = run / "run.json"
    ran = set(json.loads(rj.read_text(encoding="utf-8")).get("image_ids") or []) if rj.exists() else set()
    if not ran:
        ran = set(dets)
        print("참고: run.json 에 영상 목록이 없어 탐지 결과가 있는 영상만 평가합니다")
    files = [p for p in files if any(p.stem == i or p.stem.startswith(i) for i in ran)]
    if not files:
        raise SystemExit(f"정답 파일이 없습니다: {gt_dir}/<영상ID>.geojson")
    per_cls = defaultdict(lambda: {"st": [], "npos": 0})
    img_rows = []
    thrs = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    counts = defaultdict(lambda: defaultdict(list))        # cls → thr → [(pred, gt)]
    per_site = defaultdict(lambda: {"st": [], "npos": 0, "n": 0})   # (지역, cls) → 매칭 결과
    site_default = dict(kv.split("=") for kv in (a.site_default or []))
    type_data = []                                         # 기종 평가용 (영상, 지역, 정답 점+기종, 탐지+기종)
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
        raw_t = []
        for f in feats:
            if f.get("geometry") and f["geometry"]["type"] == "Point":
                c0 = str((f.get("properties") or {}).get("cls") or a.default_cls).strip()
                if CLS_ALIAS.get(c0):
                    raw_t.append(site_default.get(inv[iid]["site"], "unknown") if c0 in ("aircraft", "항공기") else c0)
        if any(r.get("type") for r in dets.get(iid, [])):
            type_data.append((iid, inv[iid]["site"], [(x, y, t) for (x, y, c), t in zip(gts, raw_t) if c == "aircraft"],
                              [(float(r["score"]), *(float(r[k]) for k in ("x0", "y0", "x1", "y1")), r.get("type", ""))
                               for r in dets.get(iid, []) if r["cls"] == "aircraft"
                               and inside((float(r["x0"]) + float(r["x1"])) / 2, (float(r["y0"]) + float(r["y1"])) / 2)]))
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
            st_img = []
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
                st_img.append((s, int(bi >= 0)))
            per_cls[cls]["npos"] += len(g)
            ps = per_site[(inv[iid]["site"], cls)]
            ps["st"] += st_img
            ps["npos"] += len(g)
            ps["n"] += 1
            if not g and not d:
                continue
            for t in thrs:
                counts[cls][t].append((sum(1 for x in d if x[1] >= t), len(g)))
            img_rows.append({"image_id": iid, "site": inv[iid]["site"], "acquired": inv[iid]["acquired"][:10],
                             "cls": cls, "gt": len(g), **{k: v for t in (0.3, 0.5, 0.6, 0.7) for k, v in (
                                 (f"pred@{t}", sum(1 for q, _ in st_img if q >= t)),
                                 (f"tp@{t}", sum(k_ for q, k_ in st_img if q >= t)),
                                 (f"P@{t}", round(sum(k_ for q, k_ in st_img if q >= t) / max(1, sum(1 for q, _ in st_img if q >= t)), 3)),
                                 (f"R@{t}", round(sum(k_ for q, k_ in st_img if q >= t) / max(1, len(g)), 3)))}})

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
    if len({k[0] for k, v in per_site.items() if v["npos"]}) > 1:
        lines.append("\n지역별")
        for (site, cls), v in sorted(per_site.items()):
            if not v["npos"]:
                continue
            f1, t, tp, fp = max(((2 * tp / max(tp + fp + v["npos"], 1), t, tp, fp) for t in thrs
                                 for tp, fp in [(sum(1 for s_, k in v["st"] if s_ >= t and k),
                                                 sum(1 for s_, k in v["st"] if s_ >= t and not k))]), default=(0, 0, 0, 0))
            lines.append(f"  {site:8} [{cls}] 영상 {v['n']} · 정답 {v['npos']} · AP50 {ap_of(v['st'], v['npos']):.3f} · "
                         f"최고 F1 {f1:.3f} @{t} (정밀도 {tp / max(tp + fp, 1):.2f}, 재현율 {tp / max(v['npos'], 1):.2f})")
    if type_data:
        lines += type_report(type_data, a.type_thr, a.margin)
    txt = "\n".join(lines)
    print(txt)
    (run / "eval.txt").write_text(txt, encoding="utf-8")
    if img_rows:
        with (run / "eval_images.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(img_rows[0]))
            w.writeheader()
            w.writerows(img_rows)
    print(f"\n저장: {run}/eval.txt, eval_images.csv")


TYPE_KO = {"fighter": "전투기", "aircraft_an2": "An-2", "transport_aircraft": "수송·대형", "unknown": "미상", "": "-"}


def type_report(type_data, thr, margin):
    """기종 평가: 점수 thr 이상 탐지와 정답 점을 매칭한 뒤 (정답 기종, 예측 기종) 혼동표.
    지역별 정확도를 같이 보여 '배경(비행장)으로 기종을 맞히는' 지름길 학습을 점검."""
    conf = defaultdict(int)
    site_acc = defaultdict(lambda: [0, 0])                 # (지역, 정답 기종) → [맞음, 매칭 수]
    miss = defaultdict(int)
    for iid, site, gts, dets in type_data:
        d = sorted([t for t in dets if t[0] >= thr], key=lambda t: -t[0])
        used = [False] * len(gts)
        for s, x0, y0, x1, y1, ty in d:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            cand = [(((gx - cx) ** 2 + (gy - cy) ** 2), i) for i, (gx, gy, _) in enumerate(gts)
                    if not used[i] and x0 - margin <= gx <= x1 + margin and y0 - margin <= gy <= y1 + margin]
            if not cand:
                conf[("(오탐)", ty)] += 1
                continue
            i = min(cand)[1]
            used[i] = True
            gt_t = gts[i][2]
            conf[(gt_t, ty)] += 1
            site_acc[(site, gt_t)][1] += 1
            site_acc[(site, gt_t)][0] += int(gt_t == ty)
        for (gx, gy, t), u in zip(gts, used):
            if not u:
                miss[t] += 1
    gt_types = sorted({k[0] for k in conf if k[0] != "(오탐)"} | set(miss))
    pr_types = sorted({k[1] for k in conf})
    out = [f"\n기종 평가 (점수 ≥ {thr}, 행 = 정답 기종, 열 = 예측 기종)"]
    out.append("  " + "정답\\예측".ljust(10) + "".join(TYPE_KO.get(t, t).rjust(8) for t in pr_types) + "    놓침   기종 정확도")
    for g in gt_types + ["(오탐)"]:
        row = [conf.get((g, p_), 0) for p_ in pr_types]
        tot = sum(row)
        acc = f"{conf.get((g, g), 0) / tot:.2f}" if tot and g != "(오탐)" else "-"
        out.append("  " + TYPE_KO.get(g, g).ljust(10) + "".join(str(v).rjust(8) for v in row)
                   + str(miss.get(g, "") if g != "(오탐)" else "").rjust(7) + acc.rjust(10))
    out.append("  지역별 기종 정확도 (탐지된 것 중 기종이 맞은 비율 — 지역마다 크게 다르면 배경으로 맞힌 것일 수 있음)")
    for (site, g), (ok, n) in sorted(site_acc.items()):
        out.append(f"    {site:8} {TYPE_KO.get(g, g):8} {ok}/{n} = {ok / max(n, 1):.2f}")
    return out


# ----------------------------------------------------------------- review (확인용 이미지 + 판정표)
def _font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _rgb(ds, window, bands, lo, hi, out_shape=None):
    a = ds.read(bands, window=window, out_shape=out_shape, boundless=True, fill_value=0).astype("float32")
    rgb = ((a - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1)
    return (rgb * 255).astype("uint8").transpose(1, 2, 0)


def cmd_review(a):
    import rasterio
    from PIL import Image, ImageDraw
    from rasterio.windows import Window
    root = a.root.expanduser().resolve()
    run = a.run_dir.expanduser().resolve()
    out = run / "review"
    (out / "gt_draft").mkdir(parents=True, exist_ok=True)
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig"))}
    dets = defaultdict(list)
    for r in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")):
        if float(r["score"]) >= a.thr and (not a.cls or r["cls"] == a.cls):
            dets[r["image_id"]].append(r)
    imgs = sorted({r["image_id"] for r in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig"))} |
                  set(dets), key=lambda i: inv.get(i, {}).get("acquired", i))
    if a.ids:
        imgs = [i for i in imgs if i in a.ids]
    f_s, f_m = _font(16), _font(28)
    judge_rows, miss_rows = [], []
    for iid in imgs:
        r_inv = inv[iid]
        date = r_inv["acquired"][:10]
        tag = f"{r_inv['site']}_{date}_{iid}"
        ds_ = sorted(dets.get(iid, []), key=lambda r: -float(r["score"]))
        with rasterio.open(root / r_inv["tif"]) as ds:
            bands, lo, hi = stretch_params(ds)
            # 개관도: 영상 전체 축소 + 번호
            s = max(ds.width, ds.height) / a.overview_px
            ow, oh = int(ds.width / s), int(ds.height / s)
            ov = Image.fromarray(_rgb(ds, Window(0, 0, ds.width, ds.height), bands, lo, hi, (3, oh, ow)))
            d = ImageDraw.Draw(ov)
            chips = []
            for n, r in enumerate(ds_, 1):
                x0, y0, x1, y1 = (float(r[k]) for k in ("x0", "y0", "x1", "y1"))
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                d.ellipse([cx / s - 6, cy / s - 6, cx / s + 6, cy / s + 6], outline=(255, 40, 40), width=2)
                d.text((cx / s + 7, cy / s - 9), str(n), fill=(255, 255, 0), font=f_s)
                side = max(x1 - x0, y1 - y0, 1)
                half = max(side * a.context, a.min_chip / 2)
                win = Window(cx - half, cy - half, 2 * half, 2 * half)
                c = Image.fromarray(_rgb(ds, win, bands, lo, hi)).resize((a.chip, a.chip), Image.BILINEAR)
                k = a.chip / (2 * half)
                dc = ImageDraw.Draw(c)
                dc.rectangle([(x0 - cx + half) * k, (y0 - cy + half) * k, (x1 - cx + half) * k, (y1 - cy + half) * k],
                             outline=(255, 40, 40), width=2)
                dc.rectangle([0, 0, a.chip, 22], fill=(0, 0, 0))
                dc.text((4, 2), f"#{n}  {float(r['score']):.2f}  {side * 0.5:.0f}m", fill=(255, 255, 255), font=f_s)
                chips.append(c)
                judge_rows.append([f"{tag}#{n}", iid, r_inv["site_ko"] if "site_ko" in r_inv else r_inv["site"], date, n,
                                   float(r["score"]), r["cls"], float(r["lat"]), float(r["lon"]), "", ""])
            d.rectangle([0, 0, ow, 40], fill=(0, 0, 0))
            d.text((8, 5), f"{r_inv['site']} {date}  {r_inv.get('item_type', '')}  탐지 {len(ds_)} (점수≥{a.thr})",
                   fill=(255, 255, 255), font=f_m)
            ov.save(out / f"{tag}_overview.jpg", quality=88)
        if chips:
            cols = a.cols
            rows = (len(chips) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * (a.chip + 6) + 6, rows * (a.chip + 6) + 46), (30, 30, 30))
            ImageDraw.Draw(sheet).text((8, 8), f"{r_inv['site']} {date}  {iid}  — 번호별로 판정표에 O/X 기입",
                                       fill=(255, 255, 255), font=f_m)
            for i, c in enumerate(chips):
                sheet.paste(c, (6 + (i % cols) * (a.chip + 6), 46 + (i // cols) * (a.chip + 6)))
            sheet.save(out / f"{tag}_chips.jpg", quality=90)
        miss_rows.append([iid, r_inv["site"], date, len(ds_), "", ""])
        print(f"{r_inv['site']} {date}: 탐지 {len(ds_)}개 → {tag}_chips.jpg, _overview.jpg")

    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "판정"
    head = ["번호", "영상ID", "지역", "촬영일", "칩번호", "점수", "클래스", "위도", "경도", "판정(O/X/?)", "비고"]
    ws.append(head)
    for r in judge_rows:
        ws.append(r)
    dv = DataValidation(type="list", formula1='"O,X,?"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"J2:J{len(judge_rows) + 300}")
    wm = wb.create_sheet("누락")
    wm.append(["영상ID", "지역", "촬영일", f"탐지 수(점수≥{a.thr})", "놓친 항공기 수", "비고(구름·연무 등)"])
    for r in miss_rows:
        wm.append(r)
    wg = wb.create_sheet("안내")
    for t in ["1. <지역>_<날짜>_..._chips.jpg 에서 칩마다 항공기인지 본다 (#번호, 점수, 크기 m)",
              "2. '판정' 시트 판정 칸에 O(항공기) / X(아님) / ?(판단 불가). 모형 의심은 O로 두고 비고에 '모형 의심'",
              "3. _overview.jpg(빨간 원=탐지)를 보며 원이 없는 항공기 수를 '누락' 시트에 기입",
              "4. python telepix_detect.py tally <root> <run_dir>  → 날짜별 확인 수·정밀도·재현율"]:
        wg.append([t])
    for w in (ws, wm):
        for c in w[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3A5F")
        w.freeze_panes = "A2"
    for col, wdt in zip("ABCDEFGHIJK", [44, 30, 8, 12, 7, 7, 9, 11, 11, 12, 24]):
        ws.column_dimensions[col].width = wdt
    wm.column_dimensions["A"].width = 30
    wb.save(out / "review.xlsx")
    print(f"\n저장: {out}/  (*_chips.jpg, *_overview.jpg, review.xlsx)")


def cmd_tally(a):
    from openpyxl import load_workbook
    run = a.run_dir.expanduser().resolve()
    x = run / "review" / "review.xlsx"
    wb = load_workbook(x, data_only=True)
    judged = defaultdict(list)
    pts = defaultdict(list)
    for r in wb["판정"].iter_rows(min_row=2, values_only=True):
        if not r[0]:
            continue
        j = str(r[9] or "").strip().upper()
        judged[r[1]].append((float(r[5]), j))
        if j == "O":
            pts[r[1]].append((r[8], r[7], r[6], r[10]))
    miss, meta = {}, {}
    for r in wb["누락"].iter_rows(min_row=2, values_only=True):
        if r[0]:
            miss[r[0]] = int(r[4]) if str(r[4] or "").strip().isdigit() else None
            meta[r[0]] = (r[1], r[2])
    rows, lines = [], [f"검토 집계: {run.name}"]
    tot = defaultdict(int)
    for iid, (site, date) in sorted(meta.items(), key=lambda kv: kv[1][1]):
        js = judged.get(iid, [])
        o, xx, q = (sum(1 for _, j in js if j == k) for k in ("O", "X", "?"))
        blank = sum(1 for _, j in js if j not in ("O", "X", "?"))
        m = miss.get(iid)
        prec = o / (o + xx) if o + xx else float("nan")
        rec = o / (o + m) if m is not None and o + m else float("nan")
        rows.append({"image_id": iid, "site": site, "date": date, "detected": len(js), "O": o, "X": xx, "?": q,
                     "미판정": blank, "놓침": "" if m is None else m, "확인_항공기수": "" if m is None else o + m,
                     "정밀도": round(prec, 3), "재현율": round(rec, 3)})
        for k, v in (("O", o), ("X", xx)):
            tot[k] += v
        if m is not None:                                   # 재현율은 누락 수를 적은 영상만
            tot["O_m"] += o
            tot["miss"] += m
            tot["n_m"] += 1
        lines.append(f"  {site} {date}: 탐지 {len(js):>3}  O {o:>3}  X {xx:>3}  ?{q}  놓침 {'-' if m is None else m:>3}"
                     f"  → 확인 항공기 {'-' if m is None else o + m:>3}  정밀도 {prec:.2f}  재현율 {rec:.2f}"
                     + (f"  (미판정 {blank})" if blank else ""))
        if pts.get(iid):
            feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                      "properties": {"cls": cls, "note": note or ""}} for lon, lat, cls, note in pts[iid]]
            (run / "review" / "gt_draft" / f"{iid}.geojson").write_text(
                json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False), encoding="utf-8")
    if tot["O"] + tot["X"]:
        lines.append(f"\n전체 정밀도 {tot['O'] / (tot['O'] + tot['X']):.3f}"
                     + (f" · 재현율 {tot['O_m'] / (tot['O_m'] + tot['miss']):.3f} (누락 기입 영상 {tot['n_m']}장)"
                        if tot["O_m"] + tot["miss"] else " · 재현율 - ('누락' 시트에 놓친 수를 적어야 계산)"))
    sc = sorted(s for js in judged.values() for s, j in js if j in ("O", "X"))
    if sc:
        lines.append("점수 기준별 정밀도: " + "  ".join(
            f"≥{t}: {sum(1 for js in judged.values() for s, j in js if s >= t and j == 'O') / max(1, sum(1 for js in judged.values() for s, j in js if s >= t and j in ('O', 'X'))):.2f}"
            for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)))
    txt = "\n".join(lines)
    print(txt)
    (run / "review" / "tally.txt").write_text(txt, encoding="utf-8")
    with (run / "review" / "tally.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n저장: {run}/review/tally.txt, tally.csv, gt_draft/<영상ID>.geojson (O 판정 점 — 놓친 항공기를 QGIS로 추가하면 _gt 로 사용)")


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
    d.add_argument("--upscale", type=float, default=1, help="확대 입력 배수 (학습 때 build --upscale 과 같은 값)")
    d.add_argument("--batch", type=int, default=8)
    d.add_argument("--thr", type=float, default=0.05, help="저장할 최소 점수 (평가에서 구간별로 다시 자름)")
    d.add_argument("--report-thr", type=float, default=0.3, help="화면 요약에 쓸 점수")
    d.add_argument("--iou", type=float, default=0.4, help="겹친 박스 합치는 기준(IoU). 높을수록 붙은 표적을 따로 남김")
    d.add_argument("--site-iou", nargs="*", help="지역별 NMS 기준, 예: taetan=0.6 (밀집 주기 An-2)")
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
    e.add_argument("--type-thr", type=float, default=0.4, help="기종 평가에 쓸 점수 기준 (기종 모델일 때만)")
    e.add_argument("--site-default", nargs="*", default=["gwail=fighter", "taetan=aircraft_an2"],
                   help="기종 없는 정답 점의 지역 기본 기종")
    e.set_defaults(func=cmd_eval)
    r = sp.add_parser("review", help="탐지 확인용 이미지(칩 모음·개관도)와 판정표 생성")
    r.add_argument("root", type=Path)
    r.add_argument("run_dir", type=Path)
    r.add_argument("--thr", type=float, default=0.2, help="확인할 최소 점수 (낮게 두면 놓친 후보도 보임)")
    r.add_argument("--cls", default="aircraft")
    r.add_argument("--ids", nargs="*")
    r.add_argument("--chip", type=int, default=200, help="칩 한 장 화소")
    r.add_argument("--context", type=float, default=1.5, help="박스 크기 대비 주변 포함 배수(반폭)")
    r.add_argument("--min-chip", type=float, default=120, help="칩 최소 범위(원본 화소)")
    r.add_argument("--cols", type=int, default=6)
    r.add_argument("--overview-px", type=int, default=2400)
    r.set_defaults(func=cmd_review)
    t = sp.add_parser("tally", help="판정표 집계 → 날짜별 확인 수·정밀도·재현율")
    t.add_argument("root", type=Path)
    t.add_argument("run_dir", type=Path)
    t.set_defaults(func=cmd_tally)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
