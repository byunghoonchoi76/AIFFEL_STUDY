"""2단계 기종 분류: 탐지(v6, 기종 없음)는 그대로 두고, 탐지된 항공기 주변 칩을 작은 분류 모델로 기종 구분.

왜 2단계인가: 탐지+기종을 한 모델(type_v1)로 배우면 소수 기종(An-2 학습 35대)이 밀려 탐지까지 나빠졌다.
분류만 따로 하면 탐지 성능을 잃지 않고, 소수 기종을 회전·뒤집기로 불려 균형을 맞출 수 있다.

데이터가 적어(An-2 전체 약 80대) 영상 단위 교차검증으로 평가한다 (같은 영상의 칩이 학습·검증에 섞이지 않게).

MS-C931 (conda activate rp)
  # 1) 정답 점 → 칩 + 교차검증 폴드
  python telepix_typecls.py build ~/imagery_telepix ~/datasets/tpx_typecls
  # 2) 폴드별 학습·평가 → 혼동표, 마지막에 전체 데이터로 최종 모델
  python telepix_typecls.py train ~/datasets/tpx_typecls --name typecls_v1
  # 3) 탐지 결과에 기종 붙이기 → 새 결과 폴더 (eval 의 기종 평가, assess 에 사용)
  python telepix_typecls.py apply ~/imagery_telepix ~/imagery_telepix/_detect/ft_v6_all \\
      --weights ~/models/telepix_cls/typecls_v1_full/weights/best.pt --build-json ~/datasets/tpx_typecls/build.json \\
      --out-run ft_v6_all_typed

칩·가중치는 텔레픽스 영상 파생물이므로 MS-C931 밖으로 반출하지 말 것."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from telepix_detect import stretch_params, TYPE_KO  # noqa: E402
from telepix_finetune import gt_points_typed, gt_points_raw  # noqa: E402

GSD = 0.5          # 칩은 0.5m 화소 기준으로 다시 맞춤 (영상마다 gsd 가 달라도 크기 기준이 같도록)


def chip(ds, cx, cy, chip_m, px, st):
    """(cx, cy) 화소 중심, chip_m 범위를 px×px RGB 로. 영상 화소 크기를 반영해 실제 m 범위를 맞춤."""
    from PIL import Image
    from rasterio.windows import Window
    bands, lo, hi = st
    res = abs(ds.transform.a) or GSD                     # 영상 화소 크기(m)
    S = int(round(chip_m / res))
    x0, y0 = int(round(cx - S / 2)), int(round(cy - S / 2))
    a = ds.read(bands, window=Window(x0, y0, S, S), boundless=True, fill_value=0).astype("float32")
    v = a.max(0) > 0
    img = (((a - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1) * 255).astype("uint8").transpose(1, 2, 0)
    img[~v] = 0
    return Image.fromarray(img).resize((px, px), Image.BICUBIC)


def cmd_build(a):
    import rasterio
    from PIL import Image
    root, out = a.root.expanduser().resolve(), a.out.expanduser().resolve()
    gt_dir = (a.gt or root / "_gt").expanduser().resolve()
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"이미 있습니다: {out}  (--overwrite)")
        shutil.rmtree(out)
    (out / "chips").mkdir(parents=True)
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig")) if r.get("tif")}
    site_default = dict(kv.split("=") for kv in (a.site_default or []))
    rows, per_img = [], defaultdict(lambda: defaultdict(int))
    bg_dets = defaultdict(list)                          # 영상ID → [(중심x, 중심y, 점수)] 배경 후보
    for run in [Path(x).expanduser().resolve() for x in (a.bg_run or [])]:
        for d in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")):
            if d.get("cls", "aircraft") == "aircraft" and float(d["score"]) >= a.bg_thr:
                bg_dets[d["image_id"]].append(((float(d["x0"]) + float(d["x1"])) / 2, (float(d["y0"]) + float(d["y1"])) / 2, float(d["score"])))
    for p in sorted(gt_dir.glob("*.geojson")):
        iid = p.stem
        if iid not in inv or (a.sites and inv[iid]["site"] not in a.sites):
            continue
        r = inv[iid]
        with rasterio.open(root / r["tif"]) as ds:
            st = stretch_params(ds)
            for i, (x, y, t) in enumerate(gt_points_typed(p, ds, site_default.get(r["site"], "unknown"))):
                if t not in a.types:
                    continue
                f = out / "chips" / t / f"{iid}_{i:03d}.png"
                f.parent.mkdir(exist_ok=True)
                chip(ds, x, y, a.chip_m, a.px, st).save(f)
                rows.append({"image_id": iid, "site": r["site"], "date": r["acquired"][:10], "type": t, "path": str(f)})
                per_img[iid][t] += 1
            # 배경(항공기 아님): 정답이 있는 영상에서 어떤 정답 점(헬기 포함)과도 멀리 떨어진 탐지 = 오탐 (건물·장비·도로 등)
            if bg_dets.get(iid):
                res = abs(ds.transform.a) or GSD
                g = np.array([(x, y) for x, y, *_ in gt_points_raw(p, ds)] or [(-1e9, -1e9)], dtype=float)
                cand = sorted(bg_dets[iid], key=lambda d: -d[2])
                k = 0
                for cx, cy, sc in cand:
                    if k >= a.bg_max_per_image:
                        break
                    if np.hypot(g[:, 0] - cx, g[:, 1] - cy).min() * res < a.bg_dist_m:
                        continue
                    f = out / "chips" / "background" / f"{iid}_bg{k:03d}.png"
                    f.parent.mkdir(exist_ok=True)
                    chip(ds, cx, cy, a.chip_m, a.px, st).save(f)
                    rows.append({"image_id": iid, "site": r["site"], "date": r["acquired"][:10], "type": "background", "path": str(f)})
                    per_img[iid]["background"] += 1
                    k += 1
    if not rows:
        raise SystemExit("칩이 없습니다 (_gt 정답, --types 확인)")
    classes = list(a.types) + (["background"] if any(r["type"] == "background" for r in rows) else [])
    # 영상 단위 폴드: 소수 기종 수가 많은 영상부터 폴드에 고르게 분배
    minority = min(a.types, key=lambda t: sum(v[t] for v in per_img.values()))
    order = sorted(per_img, key=lambda i: (-per_img[i][minority], -sum(per_img[i].values())))
    fold_of, load = {}, [0] * a.folds
    for iid in order:
        k = min(range(a.folds), key=lambda j: (load[j], j))
        fold_of[iid] = k
        load[k] += per_img[iid][minority] * 1000 + sum(per_img[iid].values())
    for r in rows:
        r["fold"] = fold_of[r["image_id"]]
    with (out / "chips.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def make_split(dst: Path, train_rows, val_rows):
        cnt = defaultdict(int)
        for r in train_rows:
            cnt[r["type"]] += 1
        top = max(v for k_, v in cnt.items() if k_ != "background")   # 배경 수는 불리기 기준에서 뺌
        for r in train_rows:                             # 소수 기종은 회전·뒤집기 사본으로 불림 (최대 8배)
            src = Path(r["path"])
            d = dst / "train" / r["type"]
            d.mkdir(parents=True, exist_ok=True)
            rep = (min(8, max(1, round(top / cnt[r["type"]]))) if a.balance else 1) if r["type"] != "background" else 1
            im = Image.open(src)
            augs = [im, im.rotate(90), im.rotate(180), im.rotate(270), im.transpose(Image.FLIP_LEFT_RIGHT),
                    im.transpose(Image.FLIP_TOP_BOTTOM), im.rotate(90).transpose(Image.FLIP_LEFT_RIGHT),
                    im.rotate(270).transpose(Image.FLIP_LEFT_RIGHT)]
            for k_ in range(rep):
                augs[k_].save(d / f"{src.stem}_a{k_}.png")
        for r in val_rows:
            d = dst / "val" / r["type"]
            d.mkdir(parents=True, exist_ok=True)
            (d / Path(r["path"]).name).symlink_to(r["path"])
        for t in classes:                                # 빈 클래스 폴더도 만들어 둠(클래스 순서 고정)
            (dst / "train" / t).mkdir(parents=True, exist_ok=True)
            (dst / "val" / t).mkdir(parents=True, exist_ok=True)

    for k in range(a.folds):
        make_split(out / f"fold{k}", [r for r in rows if r["fold"] != k], [r for r in rows if r["fold"] == k])
    make_split(out / "full", rows, [r for r in rows if r["fold"] == 0])   # 최종 모델 (val 은 형식상)
    (out / "build.json").write_text(json.dumps({"types": classes, "chip_m": a.chip_m, "px": a.px, "folds": a.folds,
                                                "site_default": site_default}, ensure_ascii=False, indent=1), encoding="utf-8")
    tot = defaultdict(int)
    for r in rows:
        tot[r["type"]] += 1
    print(f"칩 {len(rows)}개: " + ", ".join(f"{TYPE_KO.get(t, '배경(항공기 아님)' if t == 'background' else t)} {n}" for t, n in sorted(tot.items())))
    for k in range(a.folds):
        ids = [i for i in per_img if fold_of[i] == k]
        c = defaultdict(int)
        for i in ids:
            for t, n in per_img[i].items():
                c[t] += n
        print(f"  폴드 {k}: 영상 {len(ids)}장 · " + ", ".join(f"{TYPE_KO.get(t, t)} {n}" for t, n in sorted(c.items()))
              + "  (" + ", ".join(f"{inv[i]['site']} {inv[i]['acquired'][:10]}" for i in ids) + ")")
    if min(tot.get(t, 0) for t in a.types) < 30:
        print("주의: 30개 미만 기종이 있어 결과는 참고 수준입니다")
    print(f"저장: {out}")


def predict(model, paths, px, device, full=False):
    res = model.predict([str(p) for p in paths], imgsz=px, device=device, verbose=False)
    if full:                                              # 클래스별 확률 전체
        return [{model.names[i]: float(v) for i, v in enumerate(r.probs.data.tolist())} for r in res]
    return [(model.names[int(r.probs.top1)], float(r.probs.top1conf)) for r in res]


def cmd_train(a):
    from ultralytics import YOLO
    d = a.data.expanduser().resolve()
    b = json.loads((d / "build.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((d / "chips.csv").open(encoding="utf-8-sig")))
    project = a.project.expanduser().resolve()
    conf = defaultdict(int)
    site_acc = defaultdict(lambda: [0, 0])
    folds = range(b["folds"]) if not a.full_only else []
    for k in folds:
        m = YOLO(a.model)
        m.train(data=str(d / f"fold{k}"), epochs=a.epochs, imgsz=b["px"], batch=a.batch, device=a.device,
                project=str(project), name=f"{a.name}_fold{k}", exist_ok=True, patience=a.patience, workers=a.workers,
                degrees=180, fliplr=0.5, flipud=0.5, plots=False, verbose=False, seed=k)
        best = YOLO(str(project / f"{a.name}_fold{k}" / "weights" / "best.pt"))
        vr = [r for r in rows if int(r["fold"]) == k]
        for r, (pt, _) in zip(vr, predict(best, [r["path"] for r in vr], b["px"], a.device)):
            conf[(r["type"], pt)] += 1
            site_acc[(r["site"], r["type"])][1] += 1
            site_acc[(r["site"], r["type"])][0] += int(pt == r["type"])
        print(f"폴드 {k} 완료: 검증 칩 {len(vr)}개", flush=True)
    lines = []
    if conf:
        types = b["types"]
        KO_ = {**TYPE_KO, "background": "배경"}
        lines.append(f"\n기종 분류 교차검증 ({b['folds']}폴드, 영상 단위) — 행 = 정답, 열 = 예측")
        lines.append("  정답\\예측".ljust(12) + "".join(KO_.get(t, t).rjust(8) for t in types) + "   재현율")
        for g in types:
            row = [conf.get((g, p_), 0) for p_ in types]
            lines.append("  " + KO_.get(g, g).ljust(10) + "".join(str(v).rjust(8) for v in row)
                         + f"{conf.get((g, g), 0) / max(sum(row), 1):9.2f}")
        prec = {p_: conf.get((p_, p_), 0) / max(sum(conf.get((g, p_), 0) for g in types), 1) for p_ in types}
        lines.append("  정밀도      " + "".join(f"{prec[p_]:8.2f}" for p_ in types))
        n = sum(conf.values())
        lines.append(f"  전체 정확도 {sum(conf.get((t, t), 0) for t in types) / max(n, 1):.3f} (칩 {n}개)")
        lines.append("  지역별 (지역마다 크게 다르면 배경으로 맞힌 것일 수 있음)")
        for (site, t), (ok, nn) in sorted(site_acc.items()):
            lines.append(f"    {site:8} {TYPE_KO.get(t, t):8} {ok}/{nn} = {ok / max(nn, 1):.2f}")
        txt = "\n".join(lines)
        print(txt)
        (d / f"{a.name}_cv.txt").write_text(txt, encoding="utf-8")
    if not a.no_full:
        m = YOLO(a.model)
        m.train(data=str(d / "full"), epochs=a.epochs, imgsz=b["px"], batch=a.batch, device=a.device,
                project=str(project), name=f"{a.name}_full", exist_ok=True, patience=a.epochs, workers=a.workers,
                degrees=180, fliplr=0.5, flipud=0.5, plots=False, verbose=False)
        print(f"\n최종 모델: {project / (a.name + '_full') / 'weights' / 'best.pt'}")
    if conf:
        print(f"교차검증 결과: {d / (a.name + '_cv.txt')}")


def cmd_apply(a):
    import rasterio
    from ultralytics import YOLO
    root = a.root.expanduser().resolve()
    run = a.run_dir.expanduser().resolve()
    wdir = a.weights.expanduser().resolve()
    bj = a.build_json.expanduser() if a.build_json else None
    chip_m, px = a.chip_m, a.px
    if bj and bj.exists():                                # 학습 때와 같은 칩 범위·크기
        b = json.loads(Path(bj).read_text(encoding="utf-8"))
        chip_m, px = b.get("chip_m", chip_m), b.get("px", px)
    model = YOLO(str(wdir))
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig")) if r.get("tif")}
    rows = list(csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")))
    out = root / "_detect" / a.out_run
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_chips"
    tmp.mkdir(exist_ok=True)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r["cls"] == "aircraft" and float(r["score"]) >= a.thr:
            by[r["image_id"]].append(i)
    n = defaultdict(int)
    for iid, idx in by.items():
        with rasterio.open(root / inv[iid]["tif"]) as ds:
            st = stretch_params(ds)
            paths = []
            for i in idx:
                r = rows[i]
                p = tmp / f"{i}.png"
                chip(ds, (float(r["x0"]) + float(r["x1"])) / 2, (float(r["y0"]) + float(r["y1"])) / 2, chip_m, px, st).save(p)
                paths.append(p)
        for i, pr in zip(idx, predict(model, paths, px, a.device, full=True)):
            bg = pr.pop("background", 0.0)
            t = max(pr, key=pr.get)
            # 기종 확률 = 항공기라고 볼 때 이 기종일 확률 (배경 확률은 따로 bg_score 로)
            rows[i]["type"], rows[i]["type_score"] = t, round(pr[t] / max(sum(pr.values()), 1e-9), 3)
            rows[i]["bg_score"] = round(bg, 3)
            if bg >= a.drop_bg:
                rows[i]["_drop"] = True
                n["background"] += 1
            else:
                n[t] += 1
    shutil.rmtree(tmp, ignore_errors=True)
    dropped = [r for r in rows if r.pop("_drop", False)]
    rows = [r for r in rows if r not in dropped]
    for r in rows + dropped:
        r.setdefault("type", "")
        r.setdefault("type_score", "")
        r.setdefault("bg_score", "")
        if r["type"] is None:
            r["type"] = ""
    keys = list(dict.fromkeys(k for r in rows + dropped for k in r))
    if dropped:                                           # 배경으로 판정해 뺀 탐지 (화면·수량에서 제외, 확인용 보관)
        with (out / "rejected_bg.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(dropped)
    with (out / "detections.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    for fn in ("run.json", "detections.geojson"):
        if (run / fn).exists():
            shutil.copy2(run / fn, out / fn)
    print(f"기종 부여 (점수 ≥ {a.thr}): " + ", ".join(f"{TYPE_KO.get(t, '배경→제외' if t == 'background' else t)} {v}" for t, v in sorted(n.items()))
          + (f"  (배경 확률 ≥ {a.drop_bg} 로 뺀 탐지는 rejected_bg.csv)" if dropped else ""))
    print(f"저장: {out}/detections.csv  → eval 로 기종 평가: python telepix_detect.py eval {root} {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(required=True)
    b = sp.add_parser("build", help="정답 점 → 기종 칩 + 영상 단위 교차검증 폴드")
    b.add_argument("root", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--gt", type=Path)
    b.add_argument("--sites", nargs="*")
    b.add_argument("--types", nargs="+", default=["fighter", "aircraft_an2"])
    b.add_argument("--site-default", nargs="*", default=["gwail=fighter", "taetan=aircraft_an2"],
                   help="기종 없는 점의 기본 기종 (기종 확인을 마친 영상이면 쓰이지 않음)")
    b.add_argument("--chip-m", type=float, default=36, help="칩 한 변(m). An-2 날개폭 18m의 2배")
    b.add_argument("--px", type=int, default=128)
    b.add_argument("--folds", type=int, default=4)
    b.add_argument("--no-balance", dest="balance", action="store_false", help="소수 기종 불리기 끄기")
    b.add_argument("--bg-run", type=Path, nargs="*",
                   help="탐지 결과 폴더: 정답이 있는 영상에서 정답 점과 먼 탐지를 '배경(항공기 아님)' 클래스로 추가 (오탐 거르기)")
    b.add_argument("--bg-thr", type=float, default=0.3, help="배경 후보로 쓸 최소 탐지 점수")
    b.add_argument("--bg-dist-m", type=float, default=10, help="정답 점에서 이 거리(m) 이상 떨어진 탐지만 배경으로")
    b.add_argument("--bg-max-per-image", type=int, default=40, help="영상당 배경 칩 최대 수 (점수 높은 것부터)")
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=cmd_build)
    t = sp.add_parser("train", help="폴드별 학습·평가 + 최종 모델")
    t.add_argument("data", type=Path)
    t.add_argument("--name", default="typecls_v1")
    t.add_argument("--model", default="yolo11s-cls.pt", help="Ultralytics 분류 모델 (ImageNet 사전학습)")
    t.add_argument("--project", type=Path, default=Path("~/models/telepix_cls"))
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--device", default="0")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--full-only", action="store_true", help="교차검증 생략, 최종 모델만")
    t.add_argument("--no-full", action="store_true", help="교차검증만")
    t.set_defaults(func=cmd_train)
    p = sp.add_parser("apply", help="탐지 결과에 기종 붙이기")
    p.add_argument("root", type=Path)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-run", required=True, help="새 결과 폴더 이름 (_detect/<이름>)")
    p.add_argument("--thr", type=float, default=0.3, help="기종을 붙일 최소 탐지 점수")
    p.add_argument("--chip-m", type=float, default=36)
    p.add_argument("--px", type=int, default=128)
    p.add_argument("--drop-bg", type=float, default=0.5, help="배경 클래스가 있는 모델: 배경 확률이 이 이상이면 탐지에서 뺌")
    p.add_argument("--build-json", type=Path, help="build 폴더의 build.json (칩 범위·크기를 학습 때와 맞춤). 없으면 --chip-m/--px")
    p.add_argument("--device", default="0")
    p.set_defaults(func=cmd_apply)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
