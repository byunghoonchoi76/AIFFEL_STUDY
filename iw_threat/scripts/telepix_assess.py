"""텔레픽스 판독·탐지 결과 → 시스템 표적 입력 → 날짜별 위협도 평가 (영상 → 징후 → 위협도 연결).

1) 표적 입력 만들기
  # 분석관 확인 정답(_gt) 기준 — 권장
  python telepix_assess.py targets ~/imagery_telepix --source confirmed
  # 모델 자동 탐지(점수 0.6 이상) 기준 — 자동화 수준 비교용
  python telepix_assess.py targets ~/imagery_telepix --source auto --run ~/imagery_telepix/_detect/ft_v3_gwail --thr 0.6
    → ~/imagery_telepix/_system/<이름>/targets.json, targets.csv

2) 시스템에 넣고 날짜별 평가 (API 가 떠 있어야 함: docker compose up)
  python telepix_assess.py assess ~/imagery_telepix/_system/confirmed --api http://localhost:8080
    → timeline.csv / timeline.txt : 촬영일별 수량, 평시 기준선, 증가량, 발동 징후, 위협 등급

- 지역 = area_id TPX-<지역> (예: TPX-gwail). 같은 지역의 기존 표적은 넣기 전에 지운다.
- 장비 코드는 --site-equip 로 지정 (기본: gwail=fighter, taetan=aircraft_an2). 기종 분류 전까지는 분석관이 지역별로 지정.
- 관측 간격이 몇 달~몇 년이라 변화 분석 창을 넓혀 평가한다 (기본 최근 30일 / 평시 3650일).
- 이전 관측이 --min-baseline(기본 2)회 미만인 날짜는 '기준선 수집'으로 두고 평가하지 않는다 (첫 관측을 증가로 오판 방지).
- 영상은 입력하지 않는다. 표적 수량·위치·촬영일만 시스템에 들어간다."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULT_EQUIP = {"gwail": "fighter", "taetan": "aircraft_an2"}


def parse_ts(v: str) -> datetime:
    """'2023-04-08T05:55:48.4375Z' 같은 소수 초·Z 표기를 Python 3.10 에서도 읽도록 초 단위로 정리."""
    v = v.strip().replace("Z", "+00:00")
    v = re.sub(r"(\d{2}:\d{2}:\d{2})\.\d+", r"\1", v)
    t = datetime.fromisoformat(v)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


REVIEW_MIN_TYPE = 3     # 어느 날도 이 수 미만인 기종(오탐 1대 등)의 0대 줄에는 영상 단위 확인 표시를 붙이지 않음
Z_FLOOR_REL = 0.1       # 표시용 z 분모 하한 = 평시 수준의 10% (엔진의 판정에는 영향 없음)


def adj_z(z, delta, baseline):
    """표시·확인 표시용 z. 평시 수량이 거의 일정한 기지에서 표준편차가 0에 가까워 z가 수십으로 부푸는 것을 막음.
    엔진의 z(= 증가 ÷ 평시 표준편차)에서 표준편차를 되살려 '평시의 10%'와 비교해 큰 값을 분모로 씀."""
    if z is None or delta is None or not baseline:
        return z
    if z == 0 or delta == 0:
        return 0.0
    sd = delta / z
    return round(delta / max(abs(sd), Z_FLOOR_REL * baseline), 2)


def parse_kv(items, default):
    out = dict(default)
    for kv in items or []:
        k, _, v = kv.partition("=")
        out[k] = v
    return out


def cmd_targets(a):
    root = a.root.expanduser().resolve()
    inv = {r["id"]: r for r in csv.DictReader((root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig"))}
    equip = parse_kv(a.site_equip, DEFAULT_EQUIP)
    obs = defaultdict(list)                              # 영상ID → [(lon, lat, 기종 또는 None)]
    TYPES = ("fighter", "aircraft_an2", "transport_aircraft", "bomber")

    def typ(c):                                          # --by-type 일 때만 점별 기종 사용 (없으면 지역 장비)
        return c if a.by_type and c in TYPES else None
    if a.source == "confirmed":
        gt = (a.gt or root / "_gt").expanduser().resolve()
        for p in sorted(gt.glob("*.geojson")):
            if p.stem not in inv:
                continue
            g = json.loads(p.read_text(encoding="utf-8"))
            obs[p.stem] = [(*f["geometry"]["coordinates"][:2], typ(str((f.get("properties") or {}).get("cls") or "aircraft")))
                           for f in g.get("features", [])
                           if f.get("geometry", {}).get("type") == "Point"
                           and str((f.get("properties") or {}).get("cls") or "aircraft") in ("aircraft", "fighter", "aircraft_an2", "unknown",
                                                                                               "transport_aircraft", "bomber")]
            obs.setdefault(p.stem, [])                   # 빈 파일 = 0대 (관측했고 없었음)
    else:
        if not a.run:
            raise SystemExit("--source auto 에는 --run <탐지 결과 폴더> 가 필요합니다")
        run = a.run.expanduser().resolve()
        rj = run / "run.json"
        ran = json.loads(rj.read_text(encoding="utf-8")).get("image_ids") if rj.exists() else None
        for i in ran or []:
            obs[i] = []
        site_thr = {k: float(v) for k, v in parse_kv(a.site_thr, {}).items()}
        for r in csv.DictReader((run / "detections.csv").open(encoding="utf-8-sig")):
            thr = site_thr.get(inv.get(r["image_id"], {}).get("site"), a.thr)
            if r["cls"] == "aircraft" and float(r["score"]) >= thr:
                obs[r["image_id"]].append((float(r["lon"]), float(r["lat"]), typ(r.get("type") or "")))
            else:
                obs.setdefault(r["image_id"], [])
    # 같은 지역·같은 날 여러 장(분할 영상)은 수량이 가장 많은 한 장만
    best = {}
    for iid, pts in obs.items():
        r = inv[iid]
        key = (r["site"], r["acquired"][:10])
        if key not in best or len(pts) > len(obs[best[key]]):
            best[key] = iid
    site_types = defaultdict(set)                        # 지역에서 한 번이라도 나온 기종 → 안 보인 날은 0대로 기록
    for (site, date), iid in best.items():
        for p_ in obs[iid]:
            site_types[site].add(p_[2] or equip.get(site, "fighter"))
    rows = []
    for (site, date), iid in sorted(best.items()):
        if a.sites and site not in a.sites:
            continue
        r = inv[iid]
        groups = {t: [p_ for p_ in obs[iid] if (p_[2] or equip.get(site, "fighter")) == t]
                  for t in sorted(site_types[site] or {equip.get(site, "fighter")})}
        for eq, pts in groups.items():
            add_row(rows, a, site, r, iid, eq, pts)
    finish_targets(rows, a, root, equip)


def add_row(rows, a, site, r, iid, eq, pts):
    """지역·촬영일·기종 하나의 표적 기록."""
    if True:
        lon = sum(p[0] for p in pts) / len(pts) if pts else float(r.get("center_lon") or 0) or None
        lat = sum(p[1] for p in pts) / len(pts) if pts else float(r.get("center_lat") or 0) or None
        va = float(r.get("view_angle") or 0)
        why = []
        if a.source == "auto":                       # 자동 수량을 그대로 믿기 어려운 영상 표시
            if va >= a.review_angle:
                why.append(f"경사 {va:g}°")
            if site in (a.review_sites or []):
                why.append("밀집 주기")
        rows.append({"area_id": f"TPX-{site}", "observed_at": parse_ts(r["acquired"]).isoformat(),
                     "equipment_type": eq, "count": len(pts),
                     "lon": round(lon, 6) if lon else None, "lat": round(lat, 6) if lat else None,
                     "image_ref": f"telepix:{iid}", "sar_verified": None,
                     "view_angle": va, "review": " · ".join(why)})


def finish_targets(rows, a, root, equip):
    # 영상 단위 표시(경사·밀집)는 그 지역에 실제로 있는 기종 줄에만 (어느 날도 3대 미만인 기종의 0대 줄은 표시 안 함)
    top = defaultdict(int)
    for r in rows:
        top[(r["area_id"], r["equipment_type"])] = max(top[(r["area_id"], r["equipment_type"])], r["count"])
    for r in rows:
        if r["review"] and r["count"] == 0 and top[(r["area_id"], r["equipment_type"])] < REVIEW_MIN_TYPE:
            r["review"] = ""
    name = a.name or a.source
    out = root / "_system" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "targets.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "targets.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["area_id"])
        w.writeheader()
        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps({"source": a.source, "run": str(a.run or ""), "thr": a.thr, "site_thr": parse_kv(a.site_thr, {}),
                                               "review_angle": a.review_angle, "review_sites": a.review_sites or [], "by_type": a.by_type,
                                               "site_equip": equip}, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(f"  {r['area_id']:11} {r['observed_at'][:10]}  {r['equipment_type']:13} {r['count']:>3}대  경사 {r['view_angle']:>4g}°  "
              f"({r['image_ref']})" + (f"  ⚠ 분석관 확인 필요: {r['review']}" if r["review"] else ""))
    imgs = {r["image_ref"] for r in rows}
    nrev = {r["image_ref"] for r in rows if r["review"]}
    if nrev:
        print(f"\n분석관 확인 필요 영상 {len(nrev)}/{len(imgs)}장 — 이 영상의 자동 수량은 확인 후 입력하세요")
    print(f"\n표적 기록 {len(rows)}건 → {out}/targets.json, targets.csv")


def http(method, url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url} 실패: {e.code} {e.read()[:300]!r}")
    except urllib.error.URLError as e:
        raise SystemExit(f"API 에 연결할 수 없습니다 ({url}): {e.reason}  — docker compose up 으로 API 를 먼저 띄우세요")


LOCAL_KEYS = {"view_angle", "review"}   # API 로 보내지 않는 로컬 표시 필드


def wait_api(api, tries=24, delay=5):
    """API 컨테이너가 막 다시 빌드돼 뜨는 중이면 최대 2분 기다림."""
    import time
    for i in range(tries):
        try:
            with urllib.request.urlopen(f"{api}/health", timeout=10) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        if i == 0:
            print("API 준비 대기 중… (최대 2분)", flush=True)
        time.sleep(delay)
    raise SystemExit(f"API 가 응답하지 않습니다 ({api}/health). docker compose ps / docker compose logs --tail 50 api 확인")


SITE_KO = {"gwail": "과일", "taetan": "태탄", "chodo": "초도", "goampo": "고암포", "haeju": "해주", "sagot": "사곶"}


def cmd_demo(a):
    """지역별로 표적을 넣고 촬영일마다 평가 → share 모드 result.json (+ targets.json). 영상 패널은 IMAGERY_UI_DIR 로 따로 연결."""
    d = a.dir.expanduser().resolve()
    rows = json.loads((d / "targets.json").read_text(encoding="utf-8"))
    mp = d / "meta.json"
    is_auto = (json.loads(mp.read_text(encoding="utf-8")).get("source") == "auto") if mp.exists() else False
    label = a.label or ("자동 탐지" if is_auto else "분석관 확인")
    out_root = (a.out or d.parent.parent / "_demo").expanduser().resolve()
    api = a.api.rstrip("/")
    wait_api(api)
    by_area = defaultdict(list)
    for r in rows:
        by_area[r["area_id"]].append(r)
    for area, rs in sorted(by_area.items()):
        http("DELETE", f"{api}/targets?area_id={area}")
        http("POST", f"{api}/targets", [{k: v for k, v in r.items() if k not in LOCAL_KEYS} for r in rs])
        dates = sorted({parse_ts(r["observed_at"]) for r in rs})
        last = dates[-1]
        series, final = [], {}
        for t in dates:
            as_of = (t + timedelta(hours=1)).isoformat()
            r = http("POST", f"{api}/assess", {"area_id": area, "as_of": as_of, "explain": False,
                                               "window_days": a.window_days, "baseline_days": a.baseline_days})
            probs = {h["name"]: h["probability"] for h in r["hypotheses"]}
            day = (t.date() - last.date()).days
            series.append({"day": day, "as_of": as_of, "grade": r["grade"], "confidence": r["confidence"],
                           "top_threat": r["top_hypothesis"], "probabilities": probs,
                           "threats": {h["hypothesis_id"]: h["threat"] for h in r["hypotheses"]},
                           "indicators": sorted({c["indicator_id"] for h in r["hypotheses"] for c in h["contributions"]}),
                           "n_indicators": len(r["hypotheses"][0]["contributions"]), "elapsed_s": r.get("elapsed_s")})
            final = r
            print(f"  {area} {t.date()}  {r['grade']}  {r['top_hypothesis']} {max(probs.values()):.0%}  "
                  f"징후 {' '.join(series[-1]['indicators']) or '-'}")
        site = area[4:].lower() if area.upper().startswith("TPX-") else area
        sid = f"tpx_{site}_{'auto' if is_auto else 'confirmed'}"
        o = out_root / sid
        o.mkdir(parents=True, exist_ok=True)
        res = {"scenario": {"id": sid, "name": f"텔레픽스 실영상 — {SITE_KO.get(site, site)} ({label})", "area_id": area,
                            "real_imagery": True, "meta": {}},
               "series": series, "final": final, "evaluation": {}}
        (o / "result.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        tj = [{"area_id": area, "observed_at": r["observed_at"], "equipment_type": r["equipment_type"], "count": r["count"],
               "lat": r.get("lat"), "lon": r.get("lon"), "image_ref": r.get("image_ref"),
               "day": (parse_ts(r["observed_at"]).date() - last.date()).days} for r in rs]
        (o / "targets.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
        print(f"저장: {o}/result.json")
    print(f"\n시연 화면에 연결: -v {out_root}:/app/demo_tpx:ro -e DEMO_DIR=demo:demo_tpx")


def cmd_assess(a):
    d = a.dir.expanduser().resolve()
    rows = json.loads((d / "targets.json").read_text(encoding="utf-8"))
    mp = d / "meta.json"
    is_auto = (json.loads(mp.read_text(encoding="utf-8")).get("source") == "auto") if mp.exists() else False
    api = a.api.rstrip("/")
    wait_api(api)
    by_area = defaultdict(list)
    for r in rows:
        by_area[r["area_id"]].append(r)
    lines, out = [], []
    for area, rs in sorted(by_area.items()):
        http("DELETE", f"{api}/targets?area_id={area}")
        http("POST", f"{api}/targets", [{k: v for k, v in r.items() if k not in LOCAL_KEYS} for r in rs])
        lines.append(f"\n[{area}] 표적 {len(rs)}건 입력 · 변화 창 최근 {a.window_days}일 / 평시 {a.baseline_days}일")
        lines.append("  촬영일      장비          수량  평시  증가   z    발동 징후                      → 위협 등급(점수)  최상위 가설")
        seen = defaultdict(list)                          # 기종별 이전 관측
        for r in sorted(rs, key=lambda x: x["observed_at"]):
            t = parse_ts(r["observed_at"])
            prior = [p for p in seen[r["equipment_type"]] if t - timedelta(days=a.window_days + a.baseline_days) < p <= t - timedelta(days=a.window_days)]
            seen[r["equipment_type"]].append(t)
            if len(prior) < a.min_baseline:           # 평시 기준선이 없으면 '첫 관측 = 증가'로 오판하므로 평가 생략
                lines.append(f"  {r['observed_at'][:10]}  {r['equipment_type'][:12]:12}  {r['count']:>4}   기준선 수집 (이전 관측 {len(prior)}회 < {a.min_baseline}) — 평가 생략" + (f"  ⚠ 확인 필요({r['review']})" if r.get("review") else ""))
                out.append({"area_id": area, "date": r["observed_at"][:10], "equipment": r["equipment_type"], "count": r["count"],
                            "baseline": None, "baseline_obs": len(prior), "delta": None, "zscore": None, "imint_indicators": "",
                            "grade": "기준선 수집", "threat_score": None, "top_hypothesis": None, "probability": None,
                            "image_ref": r["image_ref"], "review": r.get("review", "")})
                continue
            as_of = (parse_ts(r["observed_at"]) + timedelta(hours=1)).isoformat()
            res = http("POST", f"{api}/assess", {"area_id": area, "as_of": as_of, "explain": False,
                                                 "window_days": a.window_days, "baseline_days": a.baseline_days})
            ch = next((c for c in res.get("changes", []) if c["equipment_type"] == r["equipment_type"]), {})
            fired = sorted({e["indicator_id"] for e in res.get("evidence", []) if e.get("source_type") == "IMINT"})
            row = {"area_id": area, "date": r["observed_at"][:10], "equipment": r["equipment_type"], "count": r["count"],
                   "baseline": ch.get("baseline_level"), "baseline_obs": ch.get("baseline_obs"), "delta": ch.get("delta"),
                   "zscore": ch.get("zscore"), "imint_indicators": " ".join(fired), "grade": res.get("grade"),
                   "threat_score": res.get("threat_score"), "top_hypothesis": res.get("top_hypothesis"),
                   "probability": res.get("probability"), "image_ref": r["image_ref"], "review": r.get("review", "")}
            row["z_adj"] = adj_z(row["zscore"], row["delta"], row["baseline"])
            if is_auto:                               # 증감이 큰 시점: 징후 판단에 직접 쓰이므로 확인 우선
                why = [row["review"]] if row["review"] else []
                zz, bb, dd = row["z_adj"], row["baseline"], row["delta"]
                if zz is not None and abs(zz) >= a.review_z:
                    why.append(f"증감 z {zz:+.1f}")
                elif zz is None and bb and dd is not None and row["baseline_obs"] and abs(dd) / bb >= a.review_rel:
                    why.append(f"증감 {dd / bb:+.0%}")
                row["review"] = " · ".join(why)
            out.append(row)
            z = "-" if row["z_adj"] is None else f"{row['z_adj']:.1f}"
            b = "-" if row["baseline"] is None or not row["baseline_obs"] else f"{row['baseline']:g}"
            dl = "-" if row["delta"] is None or not row["baseline_obs"] else f"{row['delta']:+g}"
            ts = row["threat_score"]
            lines.append(f"  {row['date']}  {row['equipment'][:12]:12}  {row['count']:>4}  {b:>4}  {dl:>4}  {z:>4}   {(row['imint_indicators'] or '-'):<30} "
                         f"→ {row['grade']} ({ts if ts is None else round(ts, 2)})  {row['top_hypothesis']} {row['probability'] and round(row['probability'], 2)}"
                         + (f"  ⚠ 확인 필요({row['review']})" if row["review"] else ""))
    txt = "\n".join(lines)
    print(txt)
    (d / "timeline.txt").write_text(txt, encoding="utf-8")
    with (d / "timeline.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = list(dict.fromkeys(k for r in out for k in r)) or ["area_id"]   # 기준선 수집 줄에는 없는 열(z_adj 등) 포함
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(out)
    flagged = defaultdict(list)                       # 영상 단위로 묶어 한 번만
    for r in out:
        if r.get("review"):
            flagged[(r["area_id"], r["date"])].append(r["equipment"])
    if flagged:
        n_img = len({(r["area_id"], r["date"]) for r in out})
        print(f"\n분석관 확인 필요 영상 {len(flagged)}/{n_img}장: "
              + ", ".join(f"{k[0]} {k[1]}({'·'.join(v)})" for k, v in flagged.items()))
    print(f"\n저장: {d}/timeline.txt, timeline.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(required=True)
    t = sp.add_parser("targets", help="정답/탐지 → 표적 입력")
    t.add_argument("root", type=Path)
    t.add_argument("--source", choices=["confirmed", "auto"], default="confirmed",
                   help="confirmed: 분석관 확인 정답(_gt) / auto: 모델 탐지(점수 기준)")
    t.add_argument("--run", type=Path, help="--source auto 일 때 탐지 결과 폴더")
    t.add_argument("--thr", type=float, default=0.6)
    t.add_argument("--site-thr", nargs="*", help="지역별 점수 기준, 예: gwail=0.45 taetan=0.3 (없으면 --thr)")
    t.add_argument("--gt", type=Path)
    t.add_argument("--sites", nargs="*")
    t.add_argument("--site-equip", nargs="*", help="지역별 장비 코드, 예: gwail=fighter taetan=aircraft_an2")
    t.add_argument("--name", help="출력 폴더 이름 (기본: confirmed / auto)")
    t.add_argument("--review-angle", type=float, default=25,
                   help="자동 탐지일 때 이 경사각(°) 이상 영상은 '분석관 확인 필요' 표시 (경사가 크면 소형기 과소 계수)")
    t.add_argument("--by-type", action="store_true",
                   help="점별 기종(정답 cls / 탐지 type 열)으로 표적을 기종별로 나눔. 기종 없는 점은 --site-equip")
    t.add_argument("--review-sites", nargs="*", help="자동 수량을 항상 확인할 지역, 예: taetan (밀집 주기 기지)")
    t.set_defaults(func=cmd_targets)
    s = sp.add_parser("assess", help="API 에 넣고 날짜별 평가")
    s.add_argument("dir", type=Path, help="targets.json 이 있는 폴더")
    s.add_argument("--api", default="http://localhost:8080")
    s.add_argument("--window-days", type=int, default=30)
    s.add_argument("--baseline-days", type=int, default=3650)
    s.add_argument("--review-z", type=float, default=1.0, help="자동 탐지 결과에서 |z| 가 이 이상이면 '확인 필요' 표시")
    s.add_argument("--review-rel", type=float, default=0.15,
                   help="z 를 못 구할 때(평시 관측 2회 이하) 평시 대비 증감 비율이 이 이상이면 '확인 필요' 표시")
    s.add_argument("--min-baseline", type=int, default=2, help="평가 전에 필요한 이전 관측 횟수 (그 전까지는 기준선 수집)")
    s.set_defaults(func=cmd_assess)
    m = sp.add_parser("demo", help="시연 화면(share 모드)에서 열 수 있는 result.json 만들기 (지역별 촬영일 평가 추이)")
    m.add_argument("dir", type=Path, help="targets.json 이 있는 폴더 (예: _system/confirmed_type)")
    m.add_argument("--api", default="http://localhost:8080")
    m.add_argument("--window-days", type=int, default=30)
    m.add_argument("--baseline-days", type=int, default=3650)
    m.add_argument("--label", default=None, help="시나리오 이름에 붙일 표시 (기본: 분석관 확인 / 자동 탐지)")
    m.add_argument("--out", type=Path, help="기본: <영상 폴더>/_demo  (영상 파생 결과이므로 저장소에 넣지 말 것)")
    m.set_defaults(func=cmd_demo)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
