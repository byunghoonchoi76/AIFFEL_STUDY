"""판독입력.xlsx → 시스템 표적 입력(targets.json / targets.csv).

  python telepix_to_targets.py ~/imagery_telepix/_inventory/판독입력.xlsx            # 확신도 '의심' 제외
  python telepix_to_targets.py ... --include-doubtful                               # '의심'도 포함
  python telepix_to_targets.py ... --post http://localhost:8000                     # API /targets 로 바로 입력

출력 형식은 API TargetEvent 와 같다: area_id, observed_at, equipment_type, count, lat, lon, image_ref, sar_verified.
- area_id = TPX-<지역코드> (예: TPX-sagot)
- 위도·경도를 비우면 같은 폴더 inventory.csv 의 영상 중심 좌표를 쓴다.
- 기만 의심 = Y 이면 sar_verified=False (시스템에서 모형·기만체 의심으로 처리)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

SITE_CODE = {"초도": "chodo", "고암포": "goampo", "과일": "gwail", "해주": "haeju", "사곶": "sagot", "태탄": "taetan"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--include-doubtful", action="store_true")
    ap.add_argument("--post", help="API 주소 (예: http://localhost:8000)")
    a = ap.parse_args()
    x = a.xlsx.expanduser().resolve()
    wb = load_workbook(x, data_only=False)

    imgs = {}
    for r in wb["영상목록"].iter_rows(min_row=2, values_only=True):
        if r[0]:
            imgs[str(r[0]).strip()] = {"site_ko": r[1], "acquired": str(r[2])}
    inv = x.parent / "inventory.csv"
    centers = {}
    if inv.exists():
        for r in csv.DictReader(inv.open(encoding="utf-8-sig")):
            if r.get("center_lat"):
                centers[r["id"]] = (float(r["center_lat"]), float(r["center_lon"]))
                if r["id"] in imgs:
                    imgs[r["id"]]["acquired"] = r["acquired"]          # 초 단위 원본 시각

    agg: dict[tuple, dict] = {}
    skipped = defaultdict(int)
    for i, r in enumerate(wb["판독입력"].iter_rows(min_row=2, values_only=True), 2):
        img, code, cnt, conf = (r[0] or ""), (r[3] or ""), r[5], (r[7] or "")
        img, code = str(img).strip(), str(code).strip()
        if not img and not code:
            continue
        if img not in imgs:
            skipped[f"영상ID 없음(행 {i})"] += 1
            continue
        if not code:
            skipped["표적 코드 비어 있음"] += 1
            continue
        if cnt is None or str(cnt).strip() == "":
            skipped["수량 비어 있음"] += 1
            continue
        if conf == "의심" and not a.include_doubtful:
            skipped["확신도 '의심'"] += 1
            continue
        lat, lon = r[8], r[9]
        if lat in (None, "") or lon in (None, ""):
            lat, lon = centers.get(img, (None, None))
        decoy = str(r[10] or "").strip().upper() == "Y"
        site = SITE_CODE.get(imgs[img]["site_ko"], str(imgs[img]["site_ko"]))
        key = (img, code, decoy)
        e = agg.setdefault(key, {"area_id": f"TPX-{site}", "observed_at": imgs[img]["acquired"].replace(" ", "T"),
                                 "equipment_type": code, "count": 0, "lat": lat, "lon": lon,
                                 "image_ref": img, "sar_verified": False if decoy else None})
        e["count"] += int(cnt)

    ev = sorted(agg.values(), key=lambda e: (e["area_id"], e["observed_at"], e["equipment_type"]))
    for e in ev:
        if not e["observed_at"].endswith("Z") and "+" not in e["observed_at"][10:]:
            e["observed_at"] += "Z"
    (x.parent / "targets.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    with (x.parent / "targets.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ev[0]) if ev else ["area_id"])
        w.writeheader()
        w.writerows(ev)

    by = defaultdict(lambda: defaultdict(int))
    for e in ev:
        by[e["area_id"]][e["observed_at"][:10]] += 1
    print(f"표적 기록 {len(ev)}건 → {x.parent}/targets.json, targets.csv")
    for s, d in sorted(by.items()):
        print(f"  {s}: 촬영일 {len(d)}개 ({', '.join(sorted(d))})")
    for k, n in skipped.items():
        print(f"  제외: {k} {n}건")

    if a.post and ev:
        import urllib.request
        req = urllib.request.Request(a.post.rstrip("/") + "/targets", data=json.dumps(ev).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            print("API 입력:", resp.read().decode())


if __name__ == "__main__":
    sys.exit(main())
