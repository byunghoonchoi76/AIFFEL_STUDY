"""정답 점 찍기 도구 (브라우저) — QGIS 없이 _gt/<영상ID>.geojson 을 만든다.

MS-C931 에서 실행
  python telepix_label.py ~/imagery_telepix --run ~/imagery_telepix/_detect/ft_v1_gwail --thr 0.1
노트북 PowerShell 에서 SSH 터널 (창은 열어 둔다)
  ssh -L 8600:localhost:8600 bh8483@100.76.102.67      (집 안에서는 @192.168.0.91)
노트북 브라우저에서
  http://localhost:8600

사용법
  - 왼쪽 전체 영상에서 볼 곳을 클릭 → 오른쪽에 원본 해상도로 확대
  - 오른쪽: 노란 점선 박스(모델 후보)를 클릭하면 항공기로 채택, 빈 곳 클릭은 새 점, 빨간 점을 다시 클릭하면 삭제
  - 방향키(또는 WASD)로 확대 창 이동, N 은 아직 채택 안 한 다음 후보로 이동, 숫자 1/2/3 으로 배율
  - [저장] → _gt/<영상ID>.geojson (기존 파일은 _gt/_bak 에 보관)
  - 항공기가 하나도 없는 영상은 [항공기 없음 저장] (빈 정답 파일 = 0대)
  - 기종: F 전투기 · G An-2(경수송) · T 수송·대형기 · H 헬기 · U 미상 으로 '현재 기종'을 고른 뒤 클릭
    (점에 현재 기종과 다른 색이면 클릭 = 기종 변경, 같은 색이면 클릭 = 삭제). 기종 없는 기존 점은 --site-default 로 표시

--run 은 후보 박스를 보여줄 탐지 결과 폴더(detections.csv). 없어도 된다.
서버는 MS-C931 자신(127.0.0.1)에만 열리고 SSH 터널로만 접속된다. ngrok 등으로 외부에 열지 말 것(상용 라이선스 영상)."""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from telepix_detect import lonlat_to_px, read_geojson, stretch_params  # noqa: E402

PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>정답 점 찍기</title>
<style>
body{margin:0;font:14px sans-serif;background:#1b1d21;color:#e6e6e6}
#bar{display:flex;gap:10px;align-items:center;padding:8px 12px;background:#2a2d33;flex-wrap:wrap}
#bar select,#bar button{font-size:14px;padding:4px 8px}
button.save{background:#2e7d32;color:#fff;border:0;border-radius:4px}
button.none{background:#555;color:#fff;border:0;border-radius:4px}
#main{display:flex;gap:12px;padding:12px;align-items:flex-start}
canvas{background:#000;cursor:crosshair}
#info{font-size:13px;color:#bbb}
#dirty{color:#ffb300;font-weight:bold}
.help{font-size:12px;color:#999;padding:0 12px 8px}
</style></head><body>
<div id="bar">
 <select id="img"></select>
 <span>배율 <select id="zoom"><option value="1">1x</option><option value="1.5" selected>1.5x</option><option value="2">2x</option><option value="3">3x</option></select></span>
 <button class="save" id="save">저장</button>
 <button class="none" id="none">항공기 없음 저장</button>
 <button class="none" id="cmode" title="B 키">후보: 박스</button>
 <span id="cls"></span>
 <button class="none" id="allcls" title="이 영상의 모든 점을 현재 기종으로">전체 → 현재 기종</button>
 <span id="info"></span><span id="dirty"></span>
</div>
<div class="help">왼쪽 클릭: 볼 곳 선택 · 오른쪽: 노란 후보 박스 클릭 = 채택, 빈 곳 클릭 = 새 점, 빨간 점 클릭 = 삭제 · 방향키/WASD 이동 · N 다음 후보 · 1/2/3 배율 · B 후보 표시 바꾸기(박스 → 중심점 → 숨김: 겹친 박스 때문에 점 찍기 어려울 때)<br>
기종: F 전투기 · G An-2 · T 수송·대형 · H 헬기 · U 미상 = 현재 기종 선택 → 새 점은 현재 기종, 다른 기종 점 클릭 = 현재 기종으로 변경, 같은 기종 점 클릭 = 삭제</div>
<div id="main"><canvas id="ov"></canvas><canvas id="cr" width="768" height="768"></canvas></div>
<script>
const $=s=>document.querySelector(s);
let candMode=0; const CMODE=['후보: 박스','후보: 중심점','후보: 숨김'];
let CLS=[], cur=null;
function cinfo(c){return CLS.find(x=>x.code===c)||{code:c,ko:c,color:'#ff3b3b',key:'?'}}
function drawCls(){$('#cls').innerHTML='현재 기종: '+CLS.map(c=>`<b style="color:${c.color};${c.code===cur?'text-decoration:underline;font-size:16px':'opacity:.55'}">${c.key} ${c.ko}</b>`).join(' ')}
let meta=null, pts=[], cands=[], cx=0, cy=0, ovImg=new Image(), crImg=new Image(), dirty=false, crKey='';
const ov=$('#ov'), cr=$('#cr'), oc=ov.getContext('2d'), cc=cr.getContext('2d');
const VIEW=768;
function span(){return VIEW/parseFloat($('#zoom').value)}          // 확대 창이 덮는 원본 화소
function setDirty(v){dirty=v;$('#dirty').textContent=v?'● 저장 안 됨':''}
async function loadList(){
  if(!CLS.length){CLS=await (await fetch('api/classes')).json(); cur=CLS[0].code; drawCls()}
  const l=await (await fetch('api/images')).json();
  $('#img').innerHTML=l.map(r=>`<option value="${r.id}">${r.site} ${r.date} ${r.gt?'✓':''} (후보 ${r.n})</option>`).join('');
}
async function loadImage(id){
  if(dirty&&!confirm('저장하지 않은 점이 있습니다. 넘어갈까요?')){$('#img').value=meta.id;return}
  meta=await (await fetch('api/meta?id='+id)).json();
  const p=await (await fetch('api/points?id='+id)).json();
  pts=p.points; cands=p.cands; setDirty(false);
  const w=Math.min(640, window.innerWidth-VIEW-50); ov.width=w; ov.height=Math.round(w*meta.H/meta.W);
  ovImg=new Image(); ovImg.onload=()=>{drawOv()}; ovImg.src='api/overview?id='+id;
  const c=cands[0]; cx=c?(c[0]+c[2])/2:meta.W/2; cy=c?(c[1]+c[3])/2:meta.H/2; loadCrop();
}
function loadCrop(){
  const s=span(); cx=Math.max(s/2,Math.min(meta.W-s/2,cx)); cy=Math.max(s/2,Math.min(meta.H-s/2,cy));
  const x0=Math.round(cx-s/2), y0=Math.round(cy-s/2), S=Math.round(s);
  const key=`${meta.id}_${x0}_${y0}_${S}`; if(key===crKey){drawCr();return} crKey=key;
  crImg=new Image(); crImg.onload=()=>drawCr(); crImg.src=`api/crop?id=${meta.id}&x=${x0}&y=${y0}&s=${S}`;
  crImg.x0=x0; crImg.y0=y0; crImg.S=S; drawOv();
}
function drawOv(){
  oc.drawImage(ovImg,0,0,ov.width,ov.height); const k=ov.width/meta.W;
  oc.fillStyle='#ffd54f'; for(const b of cands){oc.fillRect((b[0]+b[2])/2*k-1.5,(b[1]+b[3])/2*k-1.5,3,3)}
  for(const p of pts){oc.fillStyle=cinfo(p[2]).color; oc.beginPath();oc.arc(p[0]*k,p[1]*k,3,0,7);oc.fill()}
  const s=span(); oc.strokeStyle='#00e5ff'; oc.lineWidth=2; oc.strokeRect((cx-s/2)*k,(cy-s/2)*k,s*k,s*k);
  const cnt={}; for(const p of pts) cnt[p[2]]=(cnt[p[2]]||0)+1;
  $('#info').textContent=`점 ${pts.length}개 (`+Object.entries(cnt).map(([c,n])=>cinfo(c).ko+' '+n).join(', ')+`) · 후보 ${cands.length}개`;
}
function drawCr(){
  if(!crImg.complete) return; cc.drawImage(crImg,0,0,VIEW,VIEW); const k=VIEW/crImg.S, x0=crImg.x0, y0=crImg.y0;
  cc.setLineDash([5,4]); cc.strokeStyle='#ffd54f'; cc.fillStyle='#ffd54f'; cc.lineWidth=1.5;
  if(candMode===0) for(const b of cands){cc.strokeRect((b[0]-x0)*k,(b[1]-y0)*k,(b[2]-b[0])*k,(b[3]-b[1])*k)}
  if(candMode===1) for(const b of cands){cc.beginPath();cc.arc(((b[0]+b[2])/2-x0)*k,((b[1]+b[3])/2-y0)*k,3,0,7);cc.fill()}
  cc.setLineDash([]); cc.lineWidth=2;
  for(const p of pts){cc.strokeStyle=cinfo(p[2]).color; const X=(p[0]-x0)*k,Y=(p[1]-y0)*k; cc.beginPath();cc.arc(X,Y,7,0,7);cc.stroke();
    cc.beginPath();cc.moveTo(X-3,Y);cc.lineTo(X+3,Y);cc.moveTo(X,Y-3);cc.lineTo(X,Y+3);cc.stroke()}
}
ov.onclick=e=>{const r=ov.getBoundingClientRect(), k=meta.W/ov.width; cx=(e.clientX-r.left)*k; cy=(e.clientY-r.top)*k; loadCrop()};
cr.onclick=e=>{
  const r=cr.getBoundingClientRect(), k=crImg.S/VIEW, x=crImg.x0+(e.clientX-r.left)*k, y=crImg.y0+(e.clientY-r.top)*k;
  const tol=9*k; const i=pts.findIndex(p=>Math.hypot(p[0]-x,p[1]-y)<tol);
  if(i>=0){ if(pts[i][2]!==cur) pts[i][2]=cur; else pts.splice(i,1) } else {
    // 박스 모드: 박스 안 클릭 = 박스 중심 채택 / 중심점 모드: 중심점 가까이 클릭할 때만 / 숨김: 누른 자리에 그대로
    const b=candMode===0?cands.find(b=>x>=b[0]-2&&x<=b[2]+2&&y>=b[1]-2&&y<=b[3]+2)
           :candMode===1?cands.find(b=>Math.hypot((b[0]+b[2])/2-x,(b[1]+b[3])/2-y)<6*k):null;
    const q=b?[(b[0]+b[2])/2,(b[1]+b[3])/2,cur]:[x,y,cur];
    if(!pts.some(p=>Math.hypot(p[0]-q[0],p[1]-q[1])<4)) pts.push(q);
  }
  setDirty(true); drawCr(); drawOv();
};
document.onkeydown=e=>{
  if(!meta||e.target.tagName==='SELECT') return; const d=span()*0.8;
  const m={ArrowLeft:[-d,0],a:[-d,0],ArrowRight:[d,0],d:[d,0],ArrowUp:[0,-d],w:[0,-d],ArrowDown:[0,d],s:[0,d]}[e.key];
  if(m){cx+=m[0];cy+=m[1];loadCrop();e.preventDefault()}
  if(e.key==='n'||e.key==='N'){                    // 아직 판단 안 한 다음 후보로
    const rest=cands.filter(b=>!pts.some(p=>p[0]>=b[0]-2&&p[0]<=b[2]+2&&p[1]>=b[1]-2&&p[1]<=b[3]+2));
    if(!rest.length){alert('남은 후보가 없습니다');return}
    rest.sort((a,b)=>Math.hypot((a[0]+a[2])/2-cx,(a[1]+a[3])/2-cy)-Math.hypot((b[0]+b[2])/2-cx,(b[1]+b[3])/2-cy));
    const b=rest.find(b=>Math.abs((b[0]+b[2])/2-cx)>span()/2||Math.abs((b[1]+b[3])/2-cy)>span()/2)||rest[0];
    cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2; loadCrop(); return}
  if(e.key==='b'||e.key==='B'){toggleCand();return}
  const kc=CLS.find(c=>c.key.toLowerCase()===e.key.toLowerCase()); if(kc){cur=kc.code; drawCls(); return}
  if('123'.includes(e.key)){$('#zoom').value={1:'1',2:'2',3:'3'}[e.key];crKey='';loadCrop()}
};
$('#zoom').onchange=()=>{crKey='';loadCrop()};
function toggleCand(){candMode=(candMode+1)%3; $('#cmode').textContent=CMODE[candMode]; drawCr()}
$('#cmode').onclick=toggleCand;
$('#allcls').onclick=()=>{if(!pts.length) return; if(confirm(`이 영상의 점 ${pts.length}개를 모두 '${cinfo(cur).ko}'(으)로 바꿀까요?`)){for(const p of pts)p[2]=cur; setDirty(true); drawCr(); drawOv()}};
$('#img').onchange=e=>loadImage(e.target.value);
async function save(list){
  const r=await fetch('api/save?id='+meta.id,{method:'POST',body:JSON.stringify({points:list})});
  const j=await r.json(); if(j.ok){setDirty(false); alert(`저장: ${j.file} (${j.n}개)`); const v=meta.id; await loadList(); $('#img').value=v} else alert('저장 실패: '+j.error);
}
$('#save').onclick=()=>save(pts);
$('#none').onclick=()=>{if(confirm('이 영상에 항공기가 하나도 없는 것으로 저장할까요?')){pts=[];save([]);drawOv();drawCr()}};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
loadList().then(()=>loadImage($('#img').value));
</script></body></html>"""


# 기종 코드는 iw_threat/app/taxonomy.py 와 같게 (helicopter 는 고정익 정답에서 제외됨)
CLASSES = [
    {"code": "fighter", "ko": "전투기", "color": "#ff3b3b", "key": "F"},
    {"code": "aircraft_an2", "ko": "An-2", "color": "#40c4ff", "key": "G"},
    {"code": "transport_aircraft", "ko": "수송·대형", "color": "#ffab40", "key": "T"},
    {"code": "helicopter", "ko": "헬기", "color": "#b388ff", "key": "H"},
    {"code": "unknown", "ko": "미상(고정익)", "color": "#eeeeee", "key": "U"},
]


class State:
    def __init__(self, a):
        import rasterio
        self.rasterio = rasterio
        self.root = a.root.expanduser().resolve()
        self.gt = (a.gt or self.root / "_gt").expanduser().resolve()
        self.gt.mkdir(parents=True, exist_ok=True)
        self.inv = {r["id"]: r for r in csv.DictReader((self.root / "_inventory" / "inventory.csv").open(encoding="utf-8-sig"))
                    if r.get("tif")}
        self.cands = defaultdict(list)
        if a.run:
            p = a.run.expanduser().resolve() / "detections.csv"
            for r in csv.DictReader(p.open(encoding="utf-8-sig")):
                if float(r["score"]) >= a.thr and r["cls"] == "aircraft":
                    self.cands[r["image_id"]].append([float(r[k]) for k in ("x0", "y0", "x1", "y1")])
        ids = set(self.cands) if a.run and not a.all else set(self.inv)
        if a.sites:
            ids = {i for i in ids if self.inv[i]["site"] in a.sites}
        self.ids = sorted((i for i in ids if i in self.inv), key=lambda i: (self.inv[i]["site"], self.inv[i]["acquired"]))
        self.ds, self.st = {}, {}
        self.site_default = dict(kv.split("=") for kv in (a.site_default or []))

    def open(self, iid):
        if iid not in self.ds:
            self.ds[iid] = self.rasterio.open(self.root / self.inv[iid]["tif"])
            self.st[iid] = stretch_params(self.ds[iid])
        return self.ds[iid], self.st[iid]

    def rgb(self, iid, x, y, s, out=None):
        from rasterio.windows import Window
        ds, (bands, lo, hi) = self.open(iid)
        a = ds.read(bands, window=Window(x, y, s, s), out_shape=out, boundless=True, fill_value=0).astype("float32")
        v = a.max(0) > 0
        img = (((a - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1) * 255).astype("uint8").transpose(1, 2, 0)
        img[~v] = 0
        return img


def make_handler(st: State, ov_px: int):
    from PIL import Image

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body: bytes, ctype: str, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def js(self, obj, code=200):
            self.send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", code)

        def img(self, arr, fmt="JPEG"):
            b = io.BytesIO()
            Image.fromarray(arr).save(b, fmt, quality=90)
            self.send(b.getvalue(), "image/jpeg" if fmt == "JPEG" else "image/png")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self.send(PAGE.encode(), "text/html; charset=utf-8")
                if u.path == "/api/classes":
                    return self.js(CLASSES)
                if u.path == "/api/images":
                    return self.js([{"id": i, "site": st.inv[i]["site"], "date": st.inv[i]["acquired"][:10],
                                     "n": len(st.cands.get(i, [])), "gt": (st.gt / f"{i}.geojson").exists()} for i in st.ids])
                iid = q.get("id")
                if iid not in st.inv:
                    return self.js({"error": "unknown id"}, 404)
                ds, _ = st.open(iid)
                if u.path == "/api/meta":
                    return self.js({"id": iid, "W": ds.width, "H": ds.height})
                if u.path == "/api/overview":
                    s = max(ds.width, ds.height) / ov_px
                    return self.img(st.rgb(iid, 0, 0, max(ds.width, ds.height),
                                           (3, int(max(ds.width, ds.height) / s), int(max(ds.width, ds.height) / s)))
                                    [: int(ds.height / s), : int(ds.width / s)])
                if u.path == "/api/crop":
                    x, y, s = int(q["x"]), int(q["y"]), min(int(q["s"]), 2048)
                    return self.img(st.rgb(iid, x, y, s), "PNG")
                if u.path == "/api/points":
                    p = st.gt / f"{iid}.geojson"
                    pts = []
                    if p.exists():
                        feats = [f for f in read_geojson(p) if f.get("geometry") and f["geometry"]["type"] == "Point"]
                        dflt = st.site_default.get(st.inv[iid]["site"], "unknown")
                        cl = [str((f.get("properties") or {}).get("cls") or "aircraft") for f in feats]
                        cl = [dflt if c in ("aircraft", "항공기") else c for c in cl]   # 기종 없는 기존 점 → 지역 기본 기종
                        pts = [list(xy) + [c] for xy, c in zip(lonlat_to_px(ds, [f["geometry"]["coordinates"][0] for f in feats],
                                                                            [f["geometry"]["coordinates"][1] for f in feats]), cl)]
                    return self.js({"points": pts, "cands": st.cands.get(iid, [])})
                self.js({"error": "not found"}, 404)
            except Exception as e:                      # noqa: BLE001
                self.js({"error": str(e)}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            iid = parse_qs(u.query).get("id", [None])[0]
            if u.path != "/api/save" or iid not in st.inv:
                return self.js({"ok": False, "error": "bad request"}, 400)
            try:
                from rasterio.warp import transform
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                ds, _ = st.open(iid)
                pts = body.get("points", [])
                codes = {c["code"] for c in CLASSES}
                cls = [(p[2] if len(p) > 2 and p[2] in codes else "unknown") for p in pts]
                xs, ys = zip(*[ds.transform * (float(p[0]), float(p[1])) for p in pts]) if pts else ((), ())
                lons, lats = transform(ds.crs, "EPSG:4326", list(xs), list(ys)) if pts else ([], [])
                out = st.gt / f"{iid}.geojson"
                if out.exists():
                    (st.gt / "_bak").mkdir(exist_ok=True)
                    shutil.copy2(out, st.gt / "_bak" / f"{iid}_{time.strftime('%m%d_%H%M%S')}.geojson")
                out.write_text(json.dumps({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lo, 7), round(la, 7)]},
                     "properties": {"cls": c}} for lo, la, c in zip(lons, lats, cls)]}), encoding="utf-8")
                print(f"저장 {out.name}: {len(pts)}개 " + str({c: cls.count(c) for c in sorted(set(cls))}), flush=True)
                self.js({"ok": True, "file": out.name, "n": len(pts)})
            except Exception as e:                      # noqa: BLE001
                self.js({"ok": False, "error": str(e)}, 500)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--run", type=Path, help="후보 박스를 보여줄 탐지 결과 폴더 (detections.csv)")
    ap.add_argument("--thr", type=float, default=0.1, help="후보로 보여줄 최소 점수")
    ap.add_argument("--sites", nargs="*", help="예: gwail")
    ap.add_argument("--all", action="store_true", help="--run 에 없는 영상도 목록에 포함")
    ap.add_argument("--gt", type=Path, help="정답 폴더 (기본 <root>/_gt)")
    ap.add_argument("--host", default="127.0.0.1", help="기본은 MS-C931 내부만 (SSH 터널로 접속)")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--overview-px", type=int, default=1600)
    ap.add_argument("--site-default", nargs="*", default=["gwail=fighter", "taetan=aircraft_an2"],
                    help="기종 없는 기존 점의 기본 기종, 예: gwail=fighter taetan=aircraft_an2")
    a = ap.parse_args()
    st = State(a)
    if not st.ids:
        raise SystemExit("보여줄 영상이 없습니다 (--run / --sites / --all 확인)")
    print(f"영상 {len(st.ids)}장 · 정답 폴더 {st.gt}")
    print(f"노트북: ssh -L {a.port}:localhost:{a.port} bh8483@100.76.102.67  →  브라우저 http://localhost:{a.port}  · 종료 Ctrl+C")
    ThreadingHTTPServer((a.host, a.port), make_handler(st, a.overview_px)).serve_forever()


if __name__ == "__main__":
    main()
