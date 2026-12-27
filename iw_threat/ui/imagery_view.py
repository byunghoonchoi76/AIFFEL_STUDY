"""위성영상 판독 근거 패널: 평가 기준일의 영상과 이전 영상을 같은 범위로 나란히 놓고 자동 탐지·분석관 확인 위치를 겹쳐 표시.

자료는 tools/imagery/telepix_uiprep.py 가 만든 index.json + JPEG (IMAGERY_UI_DIR, 컨테이너 /app/imagery_ui).
영상은 장비 내부에서만 읽어 화면에 넣음(외부 전송 없음). 라이브러리는 milboard/vendor 의 Leaflet(동봉)."""
from __future__ import annotations

import base64
import json
import os
from functools import lru_cache
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

DIR = Path(os.environ.get("IMAGERY_UI_DIR", "/app/imagery_ui"))
VENDOR = Path(__file__).parent / "milboard" / "vendor"
TYPE_KO = {"fighter": "전투기", "aircraft_an2": "An-2", "aircraft_transport": "수송기", "helicopter": "헬기", "aircraft": "항공기"}
TYPE_COLOR = {"fighter": "#2563eb", "aircraft_an2": "#f97316", "aircraft_transport": "#a855f7", "aircraft": "#eab308"}


@lru_cache(maxsize=4)
def _index(mtime: float) -> dict:
    return json.loads((DIR / "index.json").read_text(encoding="utf-8"))


def load_index() -> dict | None:
    p = DIR / "index.json"
    return _index(p.stat().st_mtime) if p.exists() else None


@lru_cache(maxsize=64)
def _b64(name: str, mtime: float) -> str:
    return base64.b64encode((DIR / name).read_bytes()).decode()


def site_of(area: str) -> str | None:
    return area[4:].lower() if area and area.upper().startswith("TPX-") else None


def _counts(d: dict | None) -> str:
    if d is None:
        return "-"
    return " · ".join(f"{TYPE_KO.get(k, k)} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "0"


def _viewer_html(pair: list[dict], height: int) -> str:
    css = (VENDOR / "leaflet.css").read_text(encoding="utf-8")
    js = (VENDOR / "leaflet.js").read_text(encoding="utf-8")
    imgs = []
    for r in pair:
        imgs.append({**{k: r[k] for k in ("w", "h", "dets", "gt", "m_per_unit")},
                     "title": f"{r['acquired'][:10]} · 경사 {r['view_angle']:g}°",
                     "src": "data:image/jpeg;base64," + _b64(r["jpg"], (DIR / r["jpg"]).stat().st_mtime)})
    n = len(imgs)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}
body{{margin:0;font-family:sans-serif}} .wrap{{display:flex;gap:6px}} .pane{{flex:1;position:relative}}
.map{{height:{height - 40}px;background:#111;border-radius:6px}} .ttl{{position:absolute;z-index:999;right:8px;top:6px;background:#fffd;
padding:2px 8px;border-radius:4px;font-size:13px;font-weight:600}}
.bar{{font-size:12px;color:#333;padding:6px 2px;display:flex;gap:14px;align-items:center}} .dot{{display:inline-block;width:10px;height:10px;
border-radius:50%;border:2px solid #fff;margin-right:4px;vertical-align:-1px}} label{{cursor:pointer}}
.lb{{background:#000b;border:0;box-shadow:none;color:#fff;font:600 11px/1.15 sans-serif;padding:1px 4px;border-radius:3px;white-space:nowrap}}
.lb:before{{display:none}} .lb small{{font-weight:400;color:#ddd}} .nolb .lb{{display:none}}
</style><script>{js}</script></head><body>
<div class="bar"><label><input type="checkbox" id="cDet" checked> 자동 탐지</label>
<span><span class="dot" style="background:{TYPE_COLOR['fighter']}"></span>전투기</span>
<span><span class="dot" style="background:{TYPE_COLOR['aircraft_an2']}"></span>An-2</span>
<label><input type="checkbox" id="cLb" checked> 기종·확률 표기</label>
<label><input type="checkbox" id="cGt"> 분석관 확인(＋)</label>
<label><input type="checkbox" id="cSync" checked> 두 화면 같이 움직이기</label>
<span style="color:#777">표기 = 기종 분류 확률 / 탐지(항공기일) 확률 · 확대하면 표시</span></div>
<div class="wrap">{''.join(f'<div class="pane"><div class="ttl" id="t{i}"></div><div class="map" id="m{i}"></div></div>' for i in range(n))}</div>
<script>
const IM={json.dumps(imgs, ensure_ascii=False)}, KO={json.dumps(TYPE_KO, ensure_ascii=False)}, COL={json.dumps(TYPE_COLOR)};
const maps=[], det=[], gt=[];
IM.forEach((m,i)=>{{
  document.getElementById('t'+i).textContent=m.title;
  const map=L.map('m'+i,{{crs:L.CRS.Simple,minZoom:-3,maxZoom:5,zoomSnap:0.25,attributionControl:false}});
  const b=[[-m.h,0],[0,m.w]]; L.imageOverlay(m.src,b).addTo(map); map.fitBounds(b);
  const r=Math.max(2.5, 9/m.m_per_unit/2);          // 약 9m 반경 원 (그림 단위)
  const pct=v=>v==null?'-':Math.round(v*100)+'%';
  const dg=L.layerGroup(m.dets.map(p=>{{
      const c=L.circle([-p.y,p.x],{{radius:r,color:COL[p.type]||'#eab308',weight:2,fill:false}});
      const name=KO[p.type]||p.type;
      c.bindTooltip(`${{name}} ${{p.type_score!=null?pct(p.type_score):''}}<br><small>탐지 ${{pct(p.score)}}</small>`,
                    {{permanent:true,direction:'right',offset:[6,0],className:'lb'}});
      c.bindPopup(`<b>${{name}}</b><br>기종 분류 확률 ${{pct(p.type_score)}}<br>탐지(항공기일) 확률 ${{pct(p.score)}}`);
      return c}})).addTo(map);
  const lbz=()=>map.getContainer().classList.toggle('nolb', !document.getElementById('cLb').checked || map.getZoom()<0.5);
  map.on('zoomend',lbz); setTimeout(lbz,0);
  const gg=L.layerGroup(m.gt.map(p=>L.marker([-p.y,p.x],{{icon:L.divIcon({{className:'',html:'<div style="color:#22c55e;font:bold 16px sans-serif;margin:-9px 0 0 -5px">＋</div>'}})}})
      .bindPopup('분석관 확인 · '+(KO[p.type]||p.type))));
  L.control.scale({{imperial:false,metric:true}}); maps.push(map); det.push(dg); gt.push(gg);
  // 축척 막대(그림 단위 → m)
  const sc=L.control({{position:'bottomleft'}}); sc.onAdd=()=>{{const d=L.DomUtil.create('div');
    d.style.cssText='background:#fffd;padding:1px 6px;font-size:11px;border-radius:3px'; return d}}; sc.addTo(map);
  const upd=()=>{{const px=100, u=px/Math.pow(2,map.getZoom()); sc.getContainer().textContent='▬ '+Math.round(u*m.m_per_unit)+' m'}};
  map.on('zoomend',upd); upd();
}});
let lock=false;
maps.forEach((a,i)=>a.on('move',()=>{{ if(lock||!document.getElementById('cSync').checked) return; lock=true;
  maps.forEach((b,j)=>{{ if(i!==j) b.setView(a.getCenter(),a.getZoom(),{{animate:false}}) }}); lock=false; }}));
document.getElementById('cDet').onchange=e=>maps.forEach((m,i)=>e.target.checked?det[i].addTo(m):m.removeLayer(det[i]));
document.getElementById('cLb').onchange=()=>maps.forEach(m=>m.getContainer().classList.toggle('nolb', !document.getElementById('cLb').checked || m.getZoom()<0.5));
document.getElementById('cGt').onchange=e=>maps.forEach((m,i)=>e.target.checked?gt[i].addTo(m):m.removeLayer(gt[i]));
</script></body></html>"""


def imagery_panel(area: str, as_of: str | None) -> bool:
    """영상 판독 근거 패널. 표시했으면 True."""
    site = site_of(area)
    idx = load_index() if site else None
    if not idx:
        return False
    rows = sorted([r for r in idx["images"] if r["site"] == site], key=lambda r: r["acquired"])
    if not rows:
        return False
    upto = [r for r in rows if not as_of or r["acquired"] <= as_of] or rows[:1]
    st.markdown("<div class='sec'>위성영상 판독 근거 — 기준일 영상과 이전 영상 비교</div>", unsafe_allow_html=True)
    label = lambda r: f"{r['acquired'][:10]}  (경사 {r['view_angle']:g}°{' ⚠' if r['review'] else ''})"  # noqa: E731
    c1, c2 = st.columns(2)
    cur = c2.selectbox("현재 영상", upto[::-1], format_func=label, key=f"img_cur_{site}")
    prev_opts = [r for r in rows if r["acquired"] < cur["acquired"]][::-1]
    prev = c1.selectbox("비교 영상(이전)", prev_opts, format_func=label, key=f"img_prev_{site}") if prev_opts else None
    pair = [prev, cur] if prev else [cur]
    components.html(_viewer_html(pair, 560), height=560)
    m = st.columns(len(pair))
    for col, r in zip(m, pair):
        col.markdown(f"**{r['acquired'][:10]}** · 자동 {_counts(r['auto'])} · 분석관 확인 {_counts(r['confirmed'])}"
                     + (f"  \n⚠ 분석관 확인 필요: {r['review']}" if r["review"] else ""))
    with st.expander(f"촬영 이력 ({len(rows)}장)"):
        import pandas as pd
        st.dataframe(pd.DataFrame([{"촬영일": r["acquired"][:10], "경사(°)": r["view_angle"], "자동 수량": _counts(r["auto"]),
                                    "분석관 확인": _counts(r["confirmed"]), "확인 필요": r["review"] or ""} for r in rows]),
                     use_container_width=True, hide_index=True)
    st.caption("자동 탐지 원(점수 기준 이상)과 분석관 확인 ＋를 겹쳐 비교 · 두 영상은 같은 범위로 잘라 같은 위치끼리 맞춤 · "
               "영상은 장비 내부 자료로만 표시(외부 전송 없음)")
    return True
