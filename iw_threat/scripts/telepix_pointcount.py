"""점 기반 항공기 계수: 박스 대신 항공기 중심점(히트맵 봉우리)을 찾아 센다.

왜 필요한가: 줄지어 붙은 An-2는 박스가 서로 겹쳐 박스 탐지(YOLO)의 중복 제거 단계에서 지워지고,
고정 크기 박스 라벨도 맞지 않는다. 분석관 정답이 이미 '점'이므로, 점을 그대로 학습해
중심점 봉우리를 찾으면 붙어 있는 항공기도 따로 셀 수 있다 (CenterNet 방식의 중심점 히트맵).

구성: ResNet18(ImageNet 사전학습, torchvision) + 간단한 FPN → 1/4 해상도 히트맵 1장.
영상은 모두 0.5m 화소로 다시 맞춰 학습·추론 (영상마다 gsd 0.62~1.0m).

MS-C931 (conda activate rp)
  # 1) 정답 점 → 학습 타일 (검증 날짜 영상은 타일로 만들지 않고 전체 영상으로 평가)
  python telepix_pointcount.py build ~/imagery_telepix ~/datasets/tpx_pc_v1 \\
      --val-dates gwail:2026-10-11 gwail:2023-04-08 taetan:2023-09-07
  # 2) 학습 (검증 영상 전체로 점 F1·수량 오차를 보며 최고 모델 저장)
  python telepix_pointcount.py train ~/datasets/tpx_pc_v1 --root ~/imagery_telepix --name pc_v1
  # 3) 전체 영상 계수 → detections.csv (기존 eval·typecls·assess 와 같은 형식)
  python telepix_pointcount.py predict ~/imagery_telepix --weights ~/models/telepix_pc/pc_v1/best.pt \\
      --sites gwail taetan --all-images --run pc_v1_all
  python telepix_detect.py eval ~/imagery_telepix ~/imagery_telepix/_detect/pc_v1_all
  # 4) 밀집 기지(태탄)만 점 계수, 나머지는 YOLO 결과로 합치기
  python telepix_pointcount.py combine ~/imagery_telepix --base ft_v7_all --points pc_v1_all --sites taetan --run v7_pc

타일·가중치는 텔레픽스 영상 파생물이므로 MS-C931 밖으로 반출하지 말 것."""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from telepix_detect import CLS_ALIAS, load_images, stretch_params, to_lonlat  # noqa: E402
from telepix_finetune import gt_points_raw  # noqa: E402

GSD = 0.5          # 학습·추론 화소 크기(m)
STRIDE = 4         # 히트맵 축소 배율
MEAN = np.array([0.485, 0.456, 0.406], "float32")
STD = np.array([0.229, 0.224, 0.225], "float32")


# ----------------------------------------------------------------- 공통
def scale_of(ds) -> float:
    """원본 화소 → 0.5m 화소 배율 (0.75m 영상이면 1.5)."""
    return (abs(ds.transform.a) or GSD) / GSD


def read_tile(ds, st, x0n, y0n, n_nat, size):
    """원본 화소 (x0n, y0n) 에서 n_nat 화소 정사각형을 읽어 size×size uint8 RGB (0.5m) 로."""
    from PIL import Image
    from rasterio.windows import Window
    bands, lo, hi = st
    a = ds.read(bands, window=Window(x0n, y0n, n_nat, n_nat), boundless=True, fill_value=0).astype("float32")
    v = a.max(0) > 0
    img = (((a - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1) * 255).astype("uint8").transpose(1, 2, 0)
    img[~v] = 0
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR)), v.mean()


def fixed_wing(gt_p, ds, default_type):
    """정답의 고정익 점 [(x, y, 기종)] (원본 화소). 헬기는 제외."""
    out = []
    for x, y, c in gt_points_raw(gt_p, ds):
        if CLS_ALIAS.get(c) == "aircraft":
            out.append((x, y, default_type if c in ("aircraft", "항공기") else c))
    return out


def is_val(site, date, val_dates):
    return any(v in (date, site, f"{site}:{date}") for v in val_dates)


# ----------------------------------------------------------------- 모델
def make_model(pretrained=True):
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class PointNet(nn.Module):
        def __init__(self):
            super().__init__()
            try:
                m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            except Exception as e:                      # 오프라인 등: 사전학습 없이 (성능 크게 떨어짐)
                print(f"주의: ImageNet 사전학습 가중치를 받지 못했습니다 ({e}). 무작위 초기화로 진행")
                m = torchvision.models.resnet18(weights=None)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
            self.l1, self.l2, self.l3 = m.layer1, m.layer2, m.layer3
            self.lat1, self.lat2, self.lat3 = nn.Conv2d(64, 64, 1), nn.Conv2d(128, 64, 1), nn.Conv2d(256, 64, 1)
            self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 1, 1))
            self.head[-1].bias.data.fill_(-2.19)       # 초기 출력 ≈ 0.1 (대부분 배경)

        def forward(self, x):
            c1 = self.l1(self.stem(x))
            c2 = self.l2(c1)
            c3 = self.l3(c2)
            p = self.lat3(c3)
            p = F.interpolate(p, size=c2.shape[-2:], mode="nearest") + self.lat2(c2)
            p = F.interpolate(p, size=c1.shape[-2:], mode="nearest") + self.lat1(c1)
            return self.head(p)                          # 로짓, 1/4 해상도

    return PointNet()


def heatmap(points, size, sigma_cells):
    """점(0.5m 화소) → 1/4 해상도 가우시안 히트맵. 점이 있는 칸은 정확히 1."""
    h = size // STRIDE
    hm = np.zeros((h, h), "float32")
    r = int(3 * sigma_cells) + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_cells ** 2)).astype("float32")
    for x, y in points:
        cx, cy = int(x // STRIDE), int(y // STRIDE)
        if not (0 <= cx < h and 0 <= cy < h):
            continue
        x0, x1, y0, y1 = max(cx - r, 0), min(cx + r + 1, h), max(cy - r, 0), min(cy + r + 1, h)
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g[y0 - cy + r:y1 - cy + r, x0 - cx + r:x1 - cx + r])
    return hm


def focal_loss(logit, gt):
    import torch
    p = logit.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * (1 - pos)
    return -(pl.sum() + nl.sum()) / pos.sum().clamp(min=1)


def to_tensor(img):
    import torch
    x = (img.astype("float32") / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


# ----------------------------------------------------------------- 추론 (전체 영상)
def predict_image(model, ds, tile, overlap, device, min_score=0.05):
    """전체 영상 → [(x, y, score)] 원본 화소. 0.5m 로 맞춘 타일을 겹쳐 돌리고 히트맵 최대값으로 합친 뒤 봉우리 추출."""
    import torch
    import torch.nn.functional as F
    s = scale_of(ds)
    W, H = int(ds.width * s), int(ds.height * s)        # 0.5m 기준 크기
    hm = np.zeros(((H + STRIDE - 1) // STRIDE + 1, (W + STRIDE - 1) // STRIDE + 1), "float32")
    st = stretch_params(ds)
    step = tile - overlap
    n_nat = int(round(tile / s))
    batch, pos = [], []

    def flush():
        if not batch:
            return
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            out = model(torch.stack(batch).to(device)).float().sigmoid().cpu().numpy()[:, 0]
        for o, (gx, gy) in zip(out, pos):
            h, w = hm[gy:gy + o.shape[0], gx:gx + o.shape[1]].shape
            hm[gy:gy + h, gx:gx + w] = np.maximum(hm[gy:gy + h, gx:gx + w], o[:h, :w])
        batch.clear()
        pos.clear()

    for y in range(0, max(H - overlap, 1), step):
        for x in range(0, max(W - overlap, 1), step):
            img, valid = read_tile(ds, st, int(x / s), int(y / s), n_nat, tile)
            if valid < 0.05:
                continue
            batch.append(to_tensor(img))
            pos.append((x // STRIDE, y // STRIDE))
            if len(batch) == 16:
                flush()
    flush()
    t = torch.from_numpy(hm)[None, None]
    peak = (F.max_pool2d(t, 3, 1, 1) == t) & (t >= min_score)
    ys, xs = np.nonzero(peak[0, 0].numpy())
    return [((cx * STRIDE + STRIDE / 2) / s, (cy * STRIDE + STRIDE / 2) / s, float(hm[cy, cx])) for cx, cy in zip(xs, ys)]


def match(pred, gts, radius_px):
    """점수 높은 순으로 반경 안의 가장 가까운 정답과 1:1 매칭 → 각 예측이 정탐인지 [(score, ok)]."""
    used, out = set(), []
    for x, y, sc in sorted(pred, key=lambda p: -p[2]):
        best, bd = None, radius_px
        for i, (gx, gy, *_r) in enumerate(gts):
            if i in used:
                continue
            d = ((x - gx) ** 2 + (y - gy) ** 2) ** 0.5
            if d <= bd:
                best, bd = i, d
        if best is not None:
            used.add(best)
        out.append((sc, best is not None))
    return out


def evaluate(results, thrs=None):
    """results: [(site, pred, gts, radius_px)] → 점수 기준별 정밀도·재현율·F1·영상별 수량 MAE."""
    thrs = thrs or [round(0.05 * i, 2) for i in range(2, 19)]
    table = []
    for t in thrs:
        tp = fp = fn = 0
        errs = []
        for _, pred, gts, rad in results:
            p = [q for q in pred if q[2] >= t]
            m = match(p, gts, rad)
            k = sum(ok for _, ok in m)
            tp, fp, fn = tp + k, fp + len(p) - k, fn + len(gts) - k
            errs.append(abs(len(p) - len(gts)))
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        table.append({"thr": t, "prec": prec, "rec": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
                      "mae": sum(errs) / max(len(errs), 1)})
    return table


# ----------------------------------------------------------------- build
def cmd_build(a):
    import rasterio
    from PIL import Image
    root, out = a.root.expanduser().resolve(), a.out.expanduser().resolve()
    gt_dir = (a.gt or root / "_gt").expanduser().resolve()
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"이미 있습니다: {out}  (--overwrite)")
        shutil.rmtree(out)
    (out / "tiles").mkdir(parents=True)
    rng = random.Random(a.seed)
    site_default = dict(kv.split("=") for kv in (a.site_default or []))
    weight = {k: float(v) for k, v in (kv.split("=") for kv in (a.type_weight or []))}
    meta, val_ids, cnt = [], [], defaultdict(lambda: defaultdict(int))
    T = a.tile
    for im in load_images(root, a.sites, None, True):
        gt_p = gt_dir / f"{im['id']}.geojson"
        if not gt_p.exists():
            continue
        site, date = im["site"], im["acquired"][:10]
        with rasterio.open(im["tif_path"]) as ds:
            pts = fixed_wing(gt_p, ds, site_default.get(site, "unknown"))
            for _, _, t in pts:
                cnt["val" if is_val(site, date, a.val_dates) else "train"][t] += 1
            if is_val(site, date, a.val_dates):
                val_ids.append(im["id"])
                continue
            s = scale_of(ds)
            n_nat = int(round(T / s))
            st = stretch_params(ds)
            centers = []
            for x, y, t in pts:                           # 항공기 주변 (위치를 흔들어 여러 장, An-2는 더 많이)
                for _ in range(int(round(a.pos_tiles * weight.get(t, 1.0)))):
                    centers.append((x + rng.uniform(-0.35, 0.35) * n_nat, y + rng.uniform(-0.35, 0.35) * n_nat))
            for _ in range(a.bg_per_image):               # 무작위 배경 (오탐 억제)
                centers.append((rng.uniform(0, ds.width), rng.uniform(0, ds.height)))
            k = 0
            for cx, cy in centers:
                x0 = int(min(max(cx - n_nat / 2, 0), max(ds.width - n_nat, 0)))
                y0 = int(min(max(cy - n_nat / 2, 0), max(ds.height - n_nat, 0)))
                img, valid = read_tile(ds, st, x0, y0, n_nat, T)
                if valid < 0.5:
                    continue
                f = T / n_nat
                loc = [[round((x - x0) * f, 1), round((y - y0) * f, 1)] for x, y, _ in pts
                       if 0 <= (x - x0) * f < T and 0 <= (y - y0) * f < T]
                name = f"{site}_{date}_{im['id'][-10:]}_{k:04d}"
                Image.fromarray(img).save(out / "tiles" / f"{name}.png")
                meta.append({"file": f"tiles/{name}.png", "points": loc, "site": site})
                k += 1
        print(f"{'val  ' if im['id'] in val_ids else 'train'} {site} {date}  고정익 {len(pts)}" +
              ("" if im["id"] in val_ids else f"  → 타일 {k}"))
    if not meta:
        raise SystemExit("학습 타일이 없습니다 (_gt 정답, --sites, --val-dates 확인)")
    (out / "meta.json").write_text(json.dumps({"tile": T, "sigma_m": a.sigma_m, "val_ids": val_ids, "tiles": meta,
                                               "site_default": site_default, "type_counts": {k: dict(v) for k, v in cnt.items()}},
                                              ensure_ascii=False), encoding="utf-8")
    for sp in ("train", "val"):
        print(f"{sp}: " + ", ".join(f"{t} {n}" for t, n in sorted(cnt[sp].items())))
    print(f"학습 타일 {len(meta)}장 · 검증 영상 {len(val_ids)}장 → {out}/meta.json")


# ----------------------------------------------------------------- train
def run_val(model, root, gt_dir, val_ids, site_default, tile, device, radius_m):
    import rasterio
    inv = {im["id"]: im for im in load_images(root, None, val_ids, True)}
    res = []
    for iid in val_ids:
        im = inv[iid]
        with rasterio.open(im["tif_path"]) as ds:
            pred = predict_image(model, ds, tile, tile // 8, device)
            gts = fixed_wing(gt_dir / f"{iid}.geojson", ds, site_default.get(im["site"], "unknown"))
            res.append((im["site"], pred, gts, radius_m / (abs(ds.transform.a) or GSD)))
    return res


def best_row(table, key="f1"):
    return max(table, key=lambda r: (r[key], -r["thr"])) if key == "f1" else min(table, key=lambda r: (r["mae"], r["thr"]))


def cmd_train(a):
    import torch
    from PIL import Image
    d = a.data.expanduser().resolve()
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    T = meta["tile"]
    sigma = meta["sigma_m"] / GSD / STRIDE
    device = f"cuda:{a.device}" if a.device != "cpu" and torch.cuda.is_available() else "cpu"
    root = a.root.expanduser().resolve() if a.root else None
    gt_dir = (a.gt or (root / "_gt" if root else None))
    out = a.project.expanduser().resolve() / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(meta["tiles"])

        def __getitem__(self, i):
            m = meta["tiles"][i]
            img = np.asarray(Image.open(d / m["file"]).convert("RGB"))
            pts = np.array(m["points"], "float32").reshape(-1, 2)
            k = random.randrange(4)                       # 회전·뒤집기 (위성영상은 방향 무관)
            for _ in range(k):
                img = np.rot90(img)
                pts = np.stack([pts[:, 1], T - 1 - pts[:, 0]], 1) if len(pts) else pts
            if random.random() < 0.5:
                img = img[:, ::-1]
                pts = np.stack([T - 1 - pts[:, 0], pts[:, 1]], 1) if len(pts) else pts
            img = np.ascontiguousarray(img).astype("float32")
            img = (img * random.uniform(0.8, 1.2) + random.uniform(-20, 20)).clip(0, 255)  # 밝기·대비
            return to_tensor(img.astype("uint8")), torch.from_numpy(heatmap(pts, T, sigma))[None]

    dl = torch.utils.data.DataLoader(DS(), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     pin_memory=device.startswith("cuda"))
    model = make_model(not a.no_pretrained).to(device)
    back = [p for n, p in model.named_parameters() if n.startswith(("stem", "l1", "l2", "l3"))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("stem", "l1", "l2", "l3"))]
    opt = torch.optim.AdamW([{"params": back, "lr": a.lr * 0.3}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.3, a.lr], total_steps=a.epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    best, log = None, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                logit = model(x)
            loss = focal_loss(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        line = f"epoch {ep:3d}/{a.epochs}  loss {tot / len(dl):.4f}  {time.time() - t0:.0f}s"
        if root and meta["val_ids"] and (ep % a.val_every == 0 or ep == a.epochs):
            model.eval()
            res = run_val(model, root, gt_dir, meta["val_ids"], meta["site_default"], T, device, a.radius_m)
            b = best_row(evaluate(res))
            line += f"  | 검증 F1 {b['f1']:.3f} @{b['thr']} (정밀도 {b['prec']:.2f}, 재현율 {b['rec']:.2f}, 수량 MAE {b['mae']:.1f})"
            if best is None or b["f1"] > best["f1"]:
                best = dict(b, epoch=ep)
                torch.save({"model": model.state_dict(), "tile": T, "sigma_m": meta["sigma_m"], "thr": b["thr"],
                            "site_default": meta["site_default"], "epoch": ep}, out / "best.pt")
                line += "  ← 최고"
        print(line, flush=True)
        log.append(line)
    torch.save({"model": model.state_dict(), "tile": T, "sigma_m": meta["sigma_m"], "thr": (best or {}).get("thr", 0.3),
                "site_default": meta["site_default"], "epoch": a.epochs}, out / "last.pt")
    if best is None:
        shutil.copy2(out / "last.pt", out / "best.pt")
    (out / "train_log.txt").write_text("\n".join(log), encoding="utf-8")
    if best:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
        model.eval()
        res = run_val(model, root, gt_dir, meta["val_ids"], meta["site_default"], T, device, a.radius_m)
        report = val_report(res, f"최고 모델 (epoch {best['epoch']})")
        print(report)
        (out / "val.txt").write_text(report, encoding="utf-8")
    print(f"저장: {out}/best.pt")


def val_report(res, title):
    lines = [f"\n점 계수 검증: {title}  ·  매칭: 정답 점 반경 안"]
    tab = evaluate(res)
    b, m = best_row(tab), best_row(tab, "mae")
    lines.append(f"  전체  최고 F1 {b['f1']:.3f} @{b['thr']} (정밀도 {b['prec']:.2f}, 재현율 {b['rec']:.2f}) · "
                 f"수량 MAE 최소 {m['mae']:.1f}대 @{m['thr']}")
    for site in sorted({r[0] for r in res}):
        sub = [r for r in res if r[0] == site]
        tb = evaluate(sub)
        b, m = best_row(tb), best_row(tb, "mae")
        lines.append(f"  {site:8} 영상 {len(sub)} · 정답 {sum(len(r[2]) for r in sub)} · 최고 F1 {b['f1']:.3f} @{b['thr']} "
                     f"(정밀도 {b['prec']:.2f}, 재현율 {b['rec']:.2f}) · 수량 MAE 최소 {m['mae']:.1f}대 @{m['thr']}")
        for _, pred, gts, _r in sub:
            lines.append(f"           정답 {len(gts):3d}대 → 계수 @{b['thr']}: {sum(1 for p in pred if p[2] >= b['thr']):3d}대")
    return "\n".join(lines)


# ----------------------------------------------------------------- predict / combine
def cmd_predict(a):
    import rasterio
    import torch
    root = a.root.expanduser().resolve()
    device = f"cuda:{a.device}" if a.device != "cpu" and torch.cuda.is_available() else "cpu"
    ck = torch.load(a.weights.expanduser(), map_location=device)
    model = make_model(False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    T = ck["tile"]
    box_m = dict(kv.split("=") for kv in (a.site_box_m or []))
    out = root / "_detect" / a.run
    out.mkdir(parents=True, exist_ok=True)
    imgs = load_images(root, a.sites, a.ids, a.all_images)
    rows, feats, t0 = [], [], time.time()
    for k, im in enumerate(imgs, 1):
        with rasterio.open(im["tif_path"]) as ds:
            pred = predict_image(model, ds, T, T // 8, device, a.min_score)
            hb = float(box_m.get(im["site"], a.box_m)) / (abs(ds.transform.a) or GSD) / 2
            lons, lats = to_lonlat(ds, [p[0] for p in pred], [p[1] for p in pred]) if pred else ([], [])
        for (x, y, sc), lo, la in zip(pred, lons, lats):
            rows.append({"image_id": im["id"], "site": im["site"], "acquired": im["acquired"], "cls": "aircraft",
                         "score": round(sc, 3), "x0": round(x - hb, 1), "y0": round(y - hb, 1), "x1": round(x + hb, 1),
                         "y1": round(y + hb, 1), "lon": round(lo, 7), "lat": round(la, 7), "type": ""})
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lo, 7), round(la, 7)]},
                          "properties": {"image_id": im["id"], "cls": "aircraft", "score": round(sc, 3)}})
        n = sum(1 for p in pred if p[2] >= ck["thr"])
        print(f"[{k}/{len(imgs)}] {im['site']} {im['acquired'][:10]}  봉우리 {len(pred)}  (점수≥{ck['thr']}: {n}대)  {time.time() - t0:.0f}s")
    write_run(out, rows, feats, vars(a) | {"thr_best": ck["thr"]}, [im["id"] for im in imgs])
    print(f"\n저장: {out}/detections.csv  (검증 최적 점수 {ck['thr']} — assess 의 --site-thr 에 사용)")


def write_run(out, rows, feats, args, ids):
    keys = ["image_id", "site", "acquired", "cls", "score", "x0", "y0", "x1", "y1", "lon", "lat", "type"]
    with (out / "detections.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "detections.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({k: str(v) for k, v in args.items() if k != "func"} |
                                             {"images": len(ids), "image_ids": ids}, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_combine(a):
    root = a.root.expanduser().resolve()
    det = root / "_detect"
    rd = lambda n: list(csv.DictReader((det / n / "detections.csv").open(encoding="utf-8-sig")))
    base, pts = rd(a.base), rd(a.points)
    rows = [r for r in base if r["site"] not in a.sites] + [r for r in pts if r["site"] in a.sites]
    ids = []
    for n in (a.base, a.points):
        rj = det / n / "run.json"
        if rj.exists():
            ids += json.loads(rj.read_text(encoding="utf-8")).get("image_ids", [])
    out = det / a.run
    out.mkdir(parents=True, exist_ok=True)
    write_run(out, rows, [], vars(a), sorted(set(ids)))
    print(f"{', '.join(a.sites)}: 점 계수({a.points}) · 그 외: {a.base}  → {out}/detections.csv ({len(rows)}건)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(required=True)
    b = sp.add_parser("build", help="정답 점 → 학습 타일")
    b.add_argument("root", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--val-dates", nargs="+", required=True, help="검증 영상 (날짜, 지역, 지역:날짜)")
    b.add_argument("--gt", type=Path)
    b.add_argument("--sites", nargs="*", default=["gwail", "taetan"])
    b.add_argument("--site-default", nargs="*", default=["gwail=fighter", "taetan=aircraft_an2"])
    b.add_argument("--type-weight", nargs="*", default=["aircraft_an2=3"], help="기종별 타일 배수 (밀집 An-2 보강)")
    b.add_argument("--tile", type=int, default=512, help="학습 타일 (0.5m 화소)")
    b.add_argument("--pos-tiles", type=int, default=2, help="항공기 하나당 타일 수")
    b.add_argument("--bg-per-image", type=int, default=40)
    b.add_argument("--sigma-m", type=float, default=3.0, help="히트맵 가우시안 폭(m). 붙은 An-2 간격(약 20m)보다 충분히 작게")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=cmd_build)
    t = sp.add_parser("train", help="학습 + 검증 영상 평가")
    t.add_argument("data", type=Path)
    t.add_argument("--root", type=Path, help="원본 영상 폴더 (검증 평가용)")
    t.add_argument("--gt", type=Path)
    t.add_argument("--name", default="pc_v1")
    t.add_argument("--project", type=Path, default=Path("~/models/telepix_pc"))
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--val-every", type=int, default=5)
    t.add_argument("--radius-m", type=float, default=6, help="정탐 판정 반경(m): 정답 점에서 이 거리 안")
    t.add_argument("--no-pretrained", action="store_true")
    t.add_argument("--device", default="0")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=cmd_train)
    p = sp.add_parser("predict", help="전체 영상 점 계수 → detections.csv")
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--sites", nargs="*")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--all-images", action="store_true")
    p.add_argument("--run", required=True)
    p.add_argument("--min-score", type=float, default=0.05, help="저장할 최소 점수 (평가에서 구간별로 다시 자름)")
    p.add_argument("--box-m", type=float, default=15, help="호환용 박스 한 변(m): eval 매칭·기종 칩 중심에 사용")
    p.add_argument("--site-box-m", nargs="*", default=["taetan=12"], help="밀집 기지는 작게 (이웃 항공기 점과 겹치지 않게)")
    p.add_argument("--device", default="0")
    p.set_defaults(func=cmd_predict)
    c = sp.add_parser("combine", help="지정 지역만 점 계수 결과로 바꿔 합치기")
    c.add_argument("root", type=Path)
    c.add_argument("--base", required=True, help="박스 탐지 결과 폴더 이름 (예: ft_v7_all)")
    c.add_argument("--points", required=True, help="점 계수 결과 폴더 이름 (예: pc_v1_all)")
    c.add_argument("--sites", nargs="+", required=True)
    c.add_argument("--run", required=True)
    c.set_defaults(func=cmd_combine)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
