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
.bar{{font-size:12px;color:#333;padding:6px 2px;display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center}} .bar>*{{white-space:nowrap}} .dot{{display:inline-block;width:10px;height:10px;
border-radius:50%;border:2px solid #fff;margin-right:4px;vertical-align:-1px}} label{{cursor:pointer}}
.lb{{background:#000b;border:0;box-shadow:none;color:#fff;font:600 11px/1.15 sans-serif;padding:1px 4px;border-radius:3px;white-space:nowrap}}
.lb:before{{display:none}} .lb small{{font-weight:400;color:#ddd}} .lb.wk{{background:#7f1d1dcc}} .nolb .lb{{display:none}}
.main{{display:flex;gap:6px}} .wrap{{flex:1;min-width:0}} .side{{width:290px;height:{height - 40}px;display:flex;flex-direction:column;
border:1px solid #e5e7eb;border-radius:6px;font-size:12px}} .side h4{{margin:0;padding:6px 8px;font-size:13px;border-bottom:1px solid #eee}}
.side .opt{{padding:4px 8px;border-bottom:1px solid #eee;color:#555}} .side select{{font-size:12px}}
.tabs{{display:flex;border-bottom:1px solid #eee}} .tabs button{{flex:1;border:0;background:#f8fafc;padding:5px;font-size:12px;cursor:pointer}}
.tabs button.on{{background:#fff;font-weight:700;border-bottom:2px solid #ef4444}}
#list{{overflow:auto;flex:1}} .it{{padding:5px 8px;border-bottom:1px solid #f1f5f9;cursor:pointer;display:flex;gap:6px;align-items:flex-start}}
.it:hover{{background:#fef3c7}} .it .n{{color:#999;width:20px}} .tag{{display:inline-block;padding:0 5px;border-radius:3px;margin:1px 3px 0 0;
font-size:11px;color:#fff}} .t1{{background:#f59e0b}} .t2{{background:#64748b}} .t3{{background:#dc2626}} .t4{{background:#16a34a}}
.sum{{padding:5px 8px;color:#555;border-top:1px solid #eee}}
</style><script>{js}</script></head><body>
<div class="bar"><label><input type="checkbox" id="cDet" checked> 자동 탐지</label>
<span><span class="dot" style="background:{TYPE_COLOR['fighter']}"></span>전투기</span>
<span><span class="dot" style="background:{TYPE_COLOR['aircraft_an2']}"></span>An-2</span>
<label><input type="checkbox" id="cWk"> 낮은 탐지 보기(<span id="nWk">0</span>)</label>
<label><input type="checkbox" id="cLb" checked> 기종·확률 표기</label>
<label><input type="checkbox" id="cGt"> 분석관 확인(＋)</label>
<label><input type="checkbox" id="cSync" checked> 두 화면 같이 움직이기</label>
<span style="color:#777">표기 = 최종 확률(탐지 × 기종) · 탐지 60% 미만은 숨김(점선·?)</span></div>
<div class="main"><div class="wrap" style="display:flex;gap:6px">{''.join(f'<div class="pane"><div class="ttl" id="t{i}"></div><div class="map" id="m{i}"></div></div>' for i in range(n))}</div>
<div class="side"><h4>확인 대상 목록</h4>
<div class="opt">기종 확률 &lt; <select id="sT"><option>0.7</option><option selected>0.8</option><option>0.9</option></select>
 · 탐지 확률 &lt; <select id="sD"><option>0.5</option><option selected>0.6</option><option>0.7</option></select></div>
<div class="tabs" id="tabs"></div><div id="list"></div><div class="sum" id="sum"></div></div></div>
<script>
const IM={json.dumps(imgs, ensure_ascii=False)}, KO={json.dumps(TYPE_KO, ensure_ascii=False)}, COL={json.dumps(TYPE_COLOR)};
const maps=[], det=[], wk=[], gt=[], circ=[], LOW_DET=0.6;
IM.forEach((m,i)=>{{
  document.getElementById('t'+i).textContent=m.title;
  const map=L.map('m'+i,{{crs:L.CRS.Simple,minZoom:-3,maxZoom:5,zoomSnap:0.25,attributionControl:false}});
  const b=[[-m.h,0],[0,m.w]]; L.imageOverlay(m.src,b).addTo(map); map.fitBounds(b);
  // 숨겨진 탭에서 그려지면 크기가 0이라 축소된 채로 보임 → 크기가 생기면 다시 맞춤
  let fitted=false; new ResizeObserver(()=>{{ map.invalidateSize(); if(!fitted && map.getSize().x>50){{ map.fitBounds(b); fitted=true; }} }})
      .observe(map.getContainer());
  const r=Math.max(2.5, 9/m.m_per_unit/2);          // 약 9m 반경 원 (그림 단위)
  const pct=v=>v==null?'-':Math.round(v*100)+'%';
  circ.push([]);
  const dg=L.layerGroup(), wg=L.layerGroup();
  m.dets.forEach(p=>{{
      // 최종 확률 = 항공기일 확률(탐지) × 그 중 이 기종일 확률(분류). 분류 모델은 '배경' 선택지가 없어 오탐에도 높게 나오므로 단독 표기 안 함
      const fin=p.score*(p.type_score??1), weak=p.score<LOW_DET;
      const sty={{color:COL[p.type]||'#eab308',weight:weak?1.5:2,dashArray:weak?'3 3':null,fill:false}};
      const c=p.box?L.rectangle([[-p.box[1],p.box[0]],[-p.box[3],p.box[2]]],sty):L.circle([-p.y,p.x],{{...sty,radius:r}});
      const name=KO[p.type]||p.type;
      c.bindTooltip(`${{name}}${{weak?'?':''}} ${{pct(fin)}}`,{{permanent:true,direction:'right',offset:[6,0],className:'lb'+(weak?' wk':'')}});
      c.bindPopup(`<b>${{name}}${{weak?' (탐지 낮음 — 확인 필요)':''}}</b><br>최종 확률 ${{pct(fin)}}<br>`+
                  `<small>항공기일 확률(탐지) ${{pct(p.score)}}<br>항공기라면 ${{name}}일 확률(분류) ${{pct(p.type_score)}}</small>`);
      circ[circ.length-1].push(c); (weak?wg:dg).addLayer(c); }});
  dg.addTo(map);
  const lbz=()=>map.getContainer().classList.toggle('nolb', !document.getElementById('cLb').checked || map.getZoom()<0.5);
  map.on('zoomend',lbz); setTimeout(lbz,0);
  const gg=L.layerGroup(m.gt.map(p=>L.marker([-p.y,p.x],{{icon:L.divIcon({{className:'',html:'<div style="color:#22c55e;font:bold 16px sans-serif;margin:-9px 0 0 -5px">＋</div>'}})}})
      .bindPopup('분석관 확인 · '+(KO[p.type]||p.type))));
  L.control.scale({{imperial:false,metric:true}}); maps.push(map); det.push(dg); wk.push(wg); gt.push(gg);
  // 축척 막대(그림 단위 → m)
  const sc=L.control({{position:'bottomleft'}}); sc.onAdd=()=>{{const d=L.DomUtil.create('div');
    d.style.cssText='background:#fffd;padding:1px 6px;font-size:11px;border-radius:3px'; return d}}; sc.addTo(map);
  const upd=()=>{{const px=100, u=px/Math.pow(2,map.getZoom()); sc.getContainer().textContent='▬ '+Math.round(u*m.m_per_unit)+' m'}};
  map.on('zoomend',upd); upd();
}});
let lock=false;
maps.forEach((a,i)=>a.on('move',()=>{{ if(lock||!document.getElementById('cSync').checked) return; lock=true;
  maps.forEach((b,j)=>{{ if(i!==j) b.setView(a.getCenter(),a.getZoom(),{{animate:false}}) }}); lock=false; }}));
// ── 확인 대상 목록: 기종 불확실 · 탐지 낮음 · (분석관 정답이 있으면) 오탐 의심 · 놓침 의심
const MATCH_M=10; let cur=IM.length-1, hl=null;
function items(i){{
  const m=IM[i], tT=+document.getElementById('sT').value, tD=+document.getElementById('sD').value, R=MATCH_M/m.m_per_unit;
  const near=(p,arr)=>arr.some(q=>Math.hypot(p.x-q.x,p.y-q.y)<=R), out=[];
  m.dets.forEach((p,k)=>{{ const why=[];
    if(p.type_score!=null && p.type_score<tT) why.push(['t1','기종 불확실']);
    if(p.score<tD) why.push(['t2','탐지 낮음']);
    if(m.gt.length && !near(p,m.gt)) why.push(['t3','오탐 의심']);
    if(why.length) out.push({{k,p,why,key:Math.min(p.type_score??1,p.score)-(why.some(w=>w[0]==='t3')?1:0)}}); }});
  m.gt.forEach(p=>{{ if(!near(p,m.dets)) out.push({{k:-1,p,why:[['t4','놓침 의심']],key:-0.5}}); }});
  return out.sort((a,b)=>a.key-b.key);
}}
function go(i,it){{
  if(it.k>=0 && it.p.score<LOW_DET && !cWk.checked){{ cWk.checked=true; showW(); }}   // 숨긴 낮은 탐지를 누르면 보이게
  const map=maps[i]; map.setView([-it.p.y,it.p.x],2.5);
  if(hl) hl.remove();
  hl=L.circle([-it.p.y,it.p.x],{{radius:Math.max(5,16/IM[i].m_per_unit),color:'#facc15',weight:3,dashArray:'4 3',fill:false}}).addTo(map);
  if(it.k>=0) circ[i][it.k].openPopup();
}}
function render(){{
  document.getElementById('tabs').innerHTML=IM.map((m,i)=>`<button class="${{i===cur?'on':''}}" data-i="${{i}}">${{m.title.split(' ·')[0]}}</button>`).join('');
  document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>{{cur=+b.dataset.i; render()}});
  const L_=items(cur), pct=v=>v==null?'-':Math.round(v*100)+'%';
  document.getElementById('list').innerHTML=L_.length?L_.map((it,j)=>`<div class="it" data-j="${{j}}"><span class="n">${{j+1}}</span><div>
    <b>${{KO[it.p.type]||it.p.type}}</b> ${{it.k>=0?`최종 ${{pct(it.p.score*(it.p.type_score??1))}} <small style="color:#777">(탐지 ${{pct(it.p.score)}} · 기종 ${{pct(it.p.type_score)}})</small>`:'(자동 탐지 없음)'}}<br>
    ${{it.why.map(w=>`<span class="tag ${{w[0]}}">${{w[1]}}</span>`).join('')}}</div></div>`).join('')
    :'<div style="padding:10px;color:#666">기준 미달 객체 없음</div>';
  document.querySelectorAll('#list .it').forEach(d=>d.onclick=()=>go(cur,L_[+d.dataset.j]));
  const m=IM[cur], c={{}}; L_.forEach(it=>it.why.forEach(w=>c[w[1]]=(c[w[1]]||0)+1));
  document.getElementById('sum').textContent=`자동 ${{m.dets.length}}대 중 확인 대상 ${{L_.filter(x=>x.k>=0).length}}건`
    +(m.gt.length?` · 놓침 의심 ${{c['놓침 의심']||0}}건`:' · 분석관 정답 없음(오탐·놓침 미산출)');
}}
document.getElementById('sT').onchange=render; document.getElementById('sD').onchange=render; render();
const cDet=document.getElementById('cDet'), cWk=document.getElementById('cWk');
function showW(){{ maps.forEach((m,i)=>(cDet.checked&&cWk.checked)?wk[i].addTo(m):m.removeLayer(wk[i])); }}
cDet.onchange=()=>{{ maps.forEach((m,i)=>cDet.checked?det[i].addTo(m):m.removeLayer(det[i])); showW(); }};
cWk.onchange=showW;
document.getElementById('nWk').textContent=IM.map(m=>m.dets.filter(p=>p.score<LOW_DET).length).join('/');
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
    st.caption("자동 탐지 박스(점수 기준 이상)과 분석관 확인 ＋를 겹쳐 비교 · 두 영상은 같은 범위로 잘라 같은 위치끼리 맞춤 · "
               "영상은 장비 내부 자료로만 표시(외부 전송 없음)")
    return True
