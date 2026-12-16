#!/usr/bin/env python3
"""텔레픽스 제공 위성영상(Planet SkySat / Pelican) 목록 정리 + 판독용 미리보기 생성.

MS-C931에서만 실행 (영상·결과물은 레포 밖 폴더에 둠, 외부 반출 금지).
  python telepix_inventory.py ~/imagery_telepix            # 목록 CSV + 지역별 요약
  python telepix_inventory.py ~/imagery_telepix --preview   # + 미리보기 PNG, 지역별 날짜순 비교 이미지
출력: <영상폴더>/_inventory/inventory.csv, summary.txt, preview/*.png, timeline_<지역>.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

SITE_KO = {"chodo": "초도", "goampo": "고암포", "gwail": "과일", "haeju": "해주", "sagot": "사곶", "taetan": "태탄"}


def site_of(p: Path, root: Path) -> str:
    top = p.relative_to(root).parts[0]          # 예: haeju_skysat
    return top.split("_")[0]


def km(geom: dict) -> tuple[float, float]:
    pts = []
    def walk(c):                      # Polygon/MultiPolygon 모두 처리
        if c and isinstance(c[0], (int, float)):
            pts.append(c)
        else:
            for x in c:
                walk(x)
    walk(geom["coordinates"])
    xs = [c[0] for c in pts]
    ys = [c[1] for c in pts]
    lat = (max(ys) + min(ys)) / 2
    return (max(xs) - min(xs)) * 111.32 * math.cos(math.radians(lat)), (max(ys) - min(ys)) * 110.57


def center(geom: dict) -> tuple[float, float]:
    pts = []
    def walk(c):
        if c and isinstance(c[0], (int, float)):
            pts.append(c)
        else:
            for x in c:
                walk(x)
    walk(geom["coordinates"])
    ys, xs = [c[1] for c in pts], [c[0] for c in pts]
    return round((max(ys) + min(ys)) / 2, 6), round((max(xs) + min(xs)) / 2, 6)


def raster_info(tif: Path) -> dict:
    try:
        import rasterio
        with rasterio.open(tif) as ds:
            return {"width": ds.width, "height": ds.height, "bands": ds.count, "dtype": ds.dtypes[0],
                    "crs": str(ds.crs), "res_m": round(abs(ds.res[0]), 3)}
    except Exception as e:  # noqa: BLE001
        return {"raster_error": str(e)[:80]}


def preview(tif: Path, out: Path, max_px: int = 1600) -> Path | None:
    """대용량 GeoTIFF를 축소 읽기 → RGB 2~98% 늘림 → PNG. 결측(0)은 검정 유지."""
    import numpy as np
    import rasterio
    from PIL import Image
    with rasterio.open(tif) as ds:
        s = max(ds.width, ds.height) / max_px
        h, w = max(1, int(ds.height / max(s, 1))), max(1, int(ds.width / max(s, 1)))
        bands = [3, 2, 1] if ds.count >= 3 else [1, 1, 1]          # SkySat/Pelican 분석 산출물: B,G,R(,NIR) 순
        arr = ds.read(bands, out_shape=(3, h, w)).astype("float32")
        desc = [d or "" for d in ds.descriptions]
        if ds.count >= 3 and desc and desc[0].lower().startswith("red"):
            arr = ds.read([1, 2, 3], out_shape=(3, h, w)).astype("float32")
    valid = arr.sum(0) > 0
    rgb = np.zeros((h, w, 3), "uint8")
    for i in range(3):
        b = arr[i]
        lo, hi = np.percentile(b[valid], [2, 98]) if valid.any() else (0, 1)
        rgb[..., i] = (np.clip((b - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8")
    rgb[~valid] = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out)
    return out


def timeline(site: str, rows: list[dict], out: Path, tile: int = 520):
    """같은 지역 영상을 날짜순으로 나란히 (판독관 비교용). 날짜·위성·해상도·운량을 아래에 표기."""
    from PIL import Image, ImageDraw, ImageFont
    rows = [r for r in rows if r.get("preview")]
    if not rows:
        return
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 18)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    cols = min(4, len(rows))
    nrow = math.ceil(len(rows) / cols)
    sheet = Image.new("RGB", (cols * tile, nrow * (tile + 54)), "white")
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        im = Image.open(r["preview"]).convert("RGB")
        im.thumbnail((tile, tile))
        x, y = (i % cols) * tile, (i // cols) * (tile + 54)
        sheet.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        d.text((x + 8, y + tile + 4), f"{r['acquired'][:10]}  {r['item_type']}  {r['gsd']}m", fill="black", font=font)
        d.text((x + 8, y + tile + 28), f"운량 {r['cloud_percent']}% · 맑음 {r['clear_percent']}% · 경사 {r['view_angle']}°",
               fill="#444", font=font)
    sheet.save(out, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--preview", action="store_true", help="미리보기 PNG·지역별 날짜순 비교 이미지 생성")
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    outdir = root / "_inventory"
    outdir.mkdir(exist_ok=True)

    rows = []
    for meta in sorted(root.rglob("*_metadata.json")):
        if "_inventory" in meta.parts or "__MACOSX" in meta.parts:
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        pr = m.get("properties", {})
        base = meta.name[: -len("_metadata.json")]
        tifs = sorted(t for t in meta.parent.glob(base + "*.tif") if "udm" not in t.name)
        tif = tifs[0] if tifs else None
        w_km, h_km = km(m["geometry"]) if m.get("geometry") else (None, None)
        clat, clon = center(m["geometry"]) if m.get("geometry") else ("", "")
        r = {"site": site_of(meta, root), "site_ko": SITE_KO.get(site_of(meta, root), ""),
             "folder": meta.relative_to(root).parts[0], "id": m.get("id", base),
             "acquired": pr.get("acquired", ""), "item_type": pr.get("item_type", ""),
             "satellite_id": pr.get("satellite_id", ""), "gsd": pr.get("gsd", ""),
             "pixel_resolution": pr.get("pixel_resolution", ""), "cloud_percent": pr.get("cloud_percent", ""),
             "clear_percent": pr.get("clear_percent", ""), "view_angle": round(pr.get("view_angle", 0) or 0, 1),
             "sun_elevation": round(pr.get("sun_elevation", 0) or 0, 1),
             "extent_km": f"{w_km:.1f}x{h_km:.1f}" if w_km else "", "center_lat": clat, "center_lon": clon, "tif": tif.relative_to(root) if tif else "",
             "udm2": any("udm2" in t.name for t in meta.parent.glob(base + "*.tif"))}
        if tif:
            r.update(raster_info(tif))
            if a.preview:
                try:
                    r["preview"] = preview(tif, outdir / "preview" / f"{r['site']}_{r['acquired'][:10]}_{r['id']}.png")
                except Exception as e:  # noqa: BLE001
                    r["preview_error"] = str(e)[:80]
        rows.append(r)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (outdir / "inventory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[r["site"]].append(r)
    lines = [f"총 영상 {len(rows)}장 · 지역 {len(by)}곳", ""]
    for s, rs in sorted(by.items()):
        rs.sort(key=lambda r: r["acquired"])
        years = sorted({r["acquired"][:4] for r in rs})
        lines.append(f"[{SITE_KO.get(s, s)}] {len(rs)}장 · 연도 {', '.join(years)} · 위성 {', '.join(sorted({r['item_type'] for r in rs}))}")
        for r in rs:
            lines.append(f"   {r['acquired'][:16].replace('T', ' ')}  {r['item_type']:<14} gsd {r['gsd']}m  운량 {r['cloud_percent']}%  "
                         f"맑음 {r['clear_percent']}%  경사 {r['view_angle']}°  범위 {r['extent_km']}km  [{r['folder']}]")
        if a.preview:
            timeline(s, rs, outdir / f"timeline_{s}.jpg")
    # 폴더 이름과 실제 위성 종류가 다른 경우 경고
    for r in rows:
        f = r["folder"].lower()
        if ("pelican" in f and "Pelican" not in r["item_type"]) or ("skysat" in f and "SkySat" not in r["item_type"]):
            lines.append(f"주의: 폴더 '{r['folder']}' 이름과 실제 위성({r['item_type']})이 다름")
    (outdir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {outdir}/inventory.csv, summary.txt" + (", preview/, timeline_*.jpg" if a.preview else ""))


if __name__ == "__main__":
    main()
