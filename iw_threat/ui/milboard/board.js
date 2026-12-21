// 상황판 지도: MIL-STD-2525 부대 부호(milsymbol) + 확대 수준별 제대 표시 + 예하 묶음 + 좌표 없는 부대 위치 추정.
// milpdf 상황판(static/board/board.js)의 symSVG·renderMap·estimatePositions 방식을 따름. 외부 접속 없음(동봉 라이브러리·배경지도).
"use strict";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// ---------- Streamlit 컴포넌트 통신 (라이브러리 없이 최소 구현) ----------
const send = (type, data) => window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type }, data || {}), "*");

// ---------- 제대 ----------
const RANK_KO = { "군": 11, "집단군": 11, "군단": 10, "사단": 9, "여단": 8, "연대": 7, "전대": 7, "대대": 6, "중대": 5, "소대": 4, "분대": 2 };
const RANK_SYM = { "Ø": 1, "●": 2, "●●": 3, "●●●": 4, "I": 5, "II": 6, "III": 7, "X": 8, "XX": 9, "XXX": 10, "XXXX": 11 };
const ECH_NAME = { 11: "군", 10: "군단", 9: "사단", 8: "여단", 7: "연대", 6: "대대", 5: "중대", 4: "소대", 3: "반", 2: "분대", 1: "조" };
const ECH_CODE = { 1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F", 7: "G", 8: "H", 9: "I", 10: "J", 11: "K" };
function rankOf(u) {
  if (u._rank) return u._rank;
  const e = String(u.echelon || "").trim();
  let r = RANK_KO[e] || RANK_SYM[e];
  if (!r) {                                            // 제대 칸이 비면 부대 이름 끝에서 추정 (예: 제9903가상잠수함전대)
    for (const [k, v] of Object.entries(RANK_KO).sort((a, b) => b[0].length - a[0].length))
      if (String(u.name || "").endsWith(k)) { r = v; break; }
  }
  return (u._rank = r || 5);                           // 규모를 모르면 중대급으로 취급
}
const minRank = z => z <= 7 ? 10 : z <= 8 ? 9 : z <= 9 ? 7 : z <= 10 ? 6 : z <= 11 ? 5 : 1;

// 병과(기능) 부호: 부대 이름의 단어로 고름 (MIL-STD-2525B 지상 부대 기능 코드 6자리)
const FUNC = [
  [/기계화/, "UCIZ--"], [/전차|기갑/, "UCA---"], [/방사포|다연장/, "UCFR--"], [/해안포|포병|포/, "UCF---"],
  [/방공|고사/, "UCD---"], [/공병|도하/, "UCE---"], [/정찰/, "UCR---"], [/경보병|저격|특수|특작/, "UCIL--"],
  [/보병/, "UCI---"], [/항공|비행|헬기/, "UCV---"], [/의무|병원/, "USM---"], [/수송|보급|군수/, "USS---"],
  [/통신|전자전/, "UUS---"], [/화학|방화/, "UUA---"],
];
const funcOf = u => (FUNC.find(([re]) => re.test(u.name || "")) || [null, "U-----"])[1];
const sidcOf = u => u.sidc || ("S" + (u.aff || "H") + "GP" + funcOf(u) + "-" + (ECH_CODE[rankOf(u)] || "-") + "---");
// 부호 옆 글자: 번호가 있으면 번호만(예: 9101), 없으면 이름
const desig = u => { const m = String(u.name || "").match(/\d{2,}/); return m ? m[0] : String(u.name || "").replace(/^제/, ""); };
function symSVG(u, size, labels) {
  return new ms.Symbol(sidcOf(u), { size, colorMode: "Light", outlineWidth: 3, outlineColor: "rgba(255,255,255,.9)",
    infoColor: "#1f2a33", uniqueDesignation: labels ? desig(u) : "",
    higherFormation: labels === 2 && S.parent[u.id] ? desig(S.parent[u.id]) : "" });
}

// ---------- 상태 ----------
const S = { units: [], byId: {}, kids: {}, parent: {}, targets: [], estimates: [], sel: null, fitted: false, sig: "" };

// ---------- 지도 ----------
const map = L.map("map", { minZoom: 5, maxZoom: 16, zoomControl: true, attributionControl: true, preferCanvas: false });
map.setView([38.3, 126.5], 7);
map.attributionControl.setPrefix(false);
map.attributionControl.addAttribution("배경: Natural Earth(world-atlas) · 부호: milsymbol");
L.control.scale({ imperial: false, position: "bottomright" }).addTo(map);
const base = L.layerGroup().addTo(map), ringLayer = L.layerGroup().addTo(map), tgtLayer = L.layerGroup().addTo(map),
      symLayer = L.layerGroup().addTo(map);
fetch("vendor/korea_basemap.geojson").then(r => r.json()).then(g => {
  L.geoJSON(g, { interactive: false, style: f => ({ color: "#9aa5ae", weight: 0.8,
    fillColor: f.properties.name === "북한" ? "#efe6dc" : "#f4f1ea", fillOpacity: 1 }) }).addTo(base);
}).catch(() => {});

function popupHTML(u) {
  const p = S.parent[u.id], ks = S.kids[u.id] || [];
  return `<b>${esc(u.name)}</b> <span class="muted">${esc(ECH_NAME[rankOf(u)] || u.echelon || "")}</span><br>` +
    (p ? `상급: ${esc(p.name)}<br>` : (u.parent ? `상급: ${esc(u.parent)} <span class="muted">(목록에 없음)</span><br>` : "")) +
    (ks.length ? `예하: ${ks.length}개 부대<br>` : "") +
    (u.location_type ? `위치 유형: ${esc(u.location_type)}<br>` : "") +
    (u.est ? `<span style="color:#8a5a00">위치 추정 — ${esc(u.est)}</span><br>` : `좌표: ${u.lat.toFixed(4)}, ${u.lon.toFixed(4)}<br>`) +
    `<span class="muted">부호 ${esc(sidcOf(u))}</span>`;
}

function renderMap() {
  symLayer.clearLayers(); ringLayer.clearLayers();
  const z = map.getZoom(), mr = minRank(z), groups = {};
  let shown = 0, est = 0;
  S.units.filter(u => u.lat != null).forEach(u => {
    if (rankOf(u) >= mr || u.id === S.sel) {
      shown++; if (u.est) est++;
      const s = symSVG(u, 18 + 2.4 * Math.max(0, rankOf(u) - 4) + (z >= 12 ? 4 : 0), z >= 10 ? 2 : z >= 9 ? 1 : 0);
      const a = s.getAnchor(), sz = s.getSize();
      L.marker([u.lat, u.lon], { zIndexOffset: rankOf(u) * 100 + (u.id === S.sel ? 5000 : 0), title: u.name,
        icon: L.divIcon({ className: "sym" + (u.est ? " est" : ""), html: s.asSVG(), iconSize: [sz.width, sz.height], iconAnchor: [a.x, a.y] }) })
        .bindPopup(() => popupHTML(u)).on("click", () => { S.sel = u.id; }).addTo(symLayer);
      if (u.radius_m && !u.est && (z >= 12 && rankOf(u) <= 8 || u.id === S.sel))
        L.circle([u.lat, u.lon], { radius: u.radius_m, color: "#c0392b", weight: 1, dashArray: "3 4", fill: true,
          fillOpacity: 0.03, interactive: false }).addTo(ringLayer);
    } else {
      // 숨은 예하: 지도에 보이는 가장 가까운 상위 부대로 묶음
      let anc = u, hop = 0;
      while (anc && rankOf(anc) < mr && hop++ < 8) anc = S.parent[anc.id];
      const k = anc ? "u" + anc.id : "p" + (u.parent || "미상");
      (groups[k] = groups[k] || { name: anc ? desig(anc) : (u.parent ? desig({ name: u.parent }) : "미상"), us: [] }).us.push(u);
    }
  });
  Object.values(groups).forEach(({ name, us }) => {
    const lat = us.reduce((a, u) => a + u.lat, 0) / us.length, lon = us.reduce((a, u) => a + u.lon, 0) / us.length;
    L.marker([lat, lon], { zIndexOffset: -1000, icon: L.divIcon({ className: "", iconSize: null,
      html: `<div class="agg">${esc(name)} 예하 ${us.length}</div>` }) })
      .on("click", () => map.fitBounds(L.latLngBounds(us.map(u => [u.lat, u.lon])).pad(0.6), { maxZoom: 14 }))
      .addTo(symLayer);
  });
  document.getElementById("info").textContent =
    `확대 ${z} · ${mr <= 1 ? "모든 제대" : ECH_NAME[mr] + "급 이상"} · 부호 ${shown}${est ? ` (추정 ${est})` : ""} · 묶음 ${Object.keys(groups).length}` +
    (S.targets.length ? ` · 표적 ${S.targets.length}` : "");
}
map.on("zoomend", renderMap);

function renderTargets() {
  tgtLayer.clearLayers();
  S.targets.forEach(t => {
    const d = Math.min(40, 14 + 2.2 * Math.sqrt(t.count || 1)), unk = !t.unit_name;
    L.marker([t.lat, t.lon], { zIndexOffset: -500, icon: L.divIcon({ className: "", iconSize: null,
      html: `<div class="tgt${unk ? " unk" : ""}" style="width:${d}px;height:${d}px">${t.count ?? ""}</div>` }) })
      .bindPopup(`<b>${esc(t.label || t.equipment_type)}</b> ${t.count ?? ""}대<br>${esc((t.observed_at || "").slice(0, 10))}` +
                 (t.unit_name ? `<br>식별 부대: ${esc(t.unit_name)}` : "<br><span class='muted'>부대 미식별</span>") +
                 (t.image_ref ? `<br><span class="muted">${esc(t.image_ref)}</span>` : ""))
      .addTo(tgtLayer);
    if (t.title) L.marker([t.lat, t.lon], { interactive: false, icon: L.divIcon({ className: "", iconSize: null, iconAnchor: [0, -d / 2 - 2],
      html: `<div class="tlabel">${esc(t.title)}</div>` }) }).addTo(tgtLayer);
  });
  S.estimates.forEach(e => {
    L.marker([e.lat, e.lon], { icon: L.divIcon({ className: "", iconSize: null, html: `<div class="estar">★</div>` }) })
      .bindPopup(`<b>${esc(e.type_ko || e.type || "")} 추정</b><br>${esc(e.reason || "")}`).addTo(tgtLayer);
  });
}

// 좌표가 없는 부대의 위치 추정(화면에만): ① 예하부대 좌표 평균에 상급부대, ② 상급부대 둘레에 예하부대
const SPREAD_KM = { 11: 12, 10: 8, 9: 4, 8: 2.5, 7: 2, 6: 1, 5: 0.4, 4: 0.2, 3: 0.1, 2: 0.06, 1: 0.03 };
function estimatePositions() {
  S.units.forEach(u => { if (u.est) { u.lat = null; u.lon = null; } u.est = null; });
  for (let pass = 0; pass < 6; pass++) {                // ① 아래에서 위로
    let moved = false;
    S.units.forEach(u => {
      if (u.lat != null) return;
      const ks = (S.kids[u.id] || []).filter(k => k.lat != null);
      if (!ks.length) return;
      u.lat = ks.reduce((a, k) => a + k.lat, 0) / ks.length;
      u.lon = ks.reduce((a, k) => a + k.lon, 0) / ks.length;
      u.est = `예하부대 ${ks.length}개 위치의 가운데`;
      moved = true;
    });
    if (!moved) break;
  }
  S.units.slice().sort((a, b) => rankOf(b) - rankOf(a)).forEach(u => {   // ② 위에서 아래로
    if (u.lat != null) return;
    const p = S.parent[u.id];
    if (!p || p.lat == null) return;
    const sib = (S.kids[p.id] || []).filter(k => k.lat == null || (k.est && k.est.startsWith("상급")));
    const i = sib.indexOf(u), n = Math.max(sib.length, 1);
    const a = -Math.PI / 2 + 2 * Math.PI * (i < 0 ? 0 : i) / n, r = SPREAD_KM[rankOf(p)] || 1;
    u.lat = p.lat + r / 111 * Math.sin(a);
    u.lon = p.lon + r / (111 * Math.cos(p.lat * Math.PI / 180)) * Math.cos(a);
    u.est = `상급부대 ${p.name}의 위치 기준(자료에 좌표 없음)`;
  });
}

function legend(args) {
  const ex = [["SHGPUCI----I---", "적 부대(사단)"], ["SHGPUCA----H---", "적 부대(여단)"]];
  const rows = ex.map(([sid, t]) => `<div class="row"><span class="sw">${new ms.Symbol(sid, { size: 14, colorMode: "Light" }).asSVG()}</span>${t}</div>`);
  rows.push(`<div class="row"><span class="sw"><span style="opacity:.45">${new ms.Symbol("SHGPU-------F---", { size: 12, colorMode: "Light" }).asSVG()}</span></span>좌표 없음 — 위치 추정</div>`);
  rows.push(`<div class="row"><span class="sw"><span class="agg" style="transform:none;padding:0 4px">n</span></span>확대하면 펼쳐지는 예하 묶음</div>`);
  if (S.targets.length) rows.push(`<div class="row"><span class="sw"><span class="tgt" style="transform:none;width:14px;height:14px"></span></span>영상 판독 표적(숫자=수량)</div>`);
  if (S.estimates.length) rows.push(`<div class="row"><span class="sw" style="color:#e67e22">★</span>미식별 군집 추정</div>`);
  document.getElementById("legend").innerHTML = rows.join("");
}

function load(args) {
  const sig = JSON.stringify([args.units, args.targets, args.estimates]);
  if (sig === S.sig) return;
  S.sig = sig;
  S.units = (args.units || []).map((u, i) => ({ ...u, id: i, lat: u.lat == null || u.lat === "" ? null : +u.lat,
                                                 lon: u.lon == null || u.lon === "" ? null : +u.lon }));
  S.byId = {}; S.kids = {}; S.parent = {};
  const byKey = {};
  S.units.forEach(u => { S.byId[u.id] = u; byKey[u.key || u.name] = u; if (u.name) byKey[u.name] = byKey[u.name] || u; });
  S.units.forEach(u => {
    const p = u.parent_key && byKey[u.parent_key] || u.parent && byKey[u.parent];
    if (p && p !== u) { S.parent[u.id] = p; (S.kids[p.id] = S.kids[p.id] || []).push(u); }
  });
  S.targets = (args.targets || []).filter(t => t.lat != null && t.lon != null);
  S.estimates = (args.estimates || []).filter(e => e.lat != null && e.lon != null);
  estimatePositions();
  legend(args);
  renderTargets();
  S.touched = false;
  S.fit = S.units.filter(u => u.lat != null).map(u => [u.lat, u.lon]).concat(S.targets.map(t => [t.lat, t.lon]));
  fitView();
}
// 처음 그릴 때는 프레임 크기가 0일 수 있어, 크기가 잡힌 뒤 범위를 맞춤
function fitView(tries = 0) {
  const el = document.getElementById("map");
  if ((!el.clientWidth || !el.clientHeight) && tries < 40) return setTimeout(() => fitView(tries + 1), 50);
  map.invalidateSize();
  if (S.fit && S.fit.length) map.fitBounds(L.latLngBounds(S.fit).pad(0.25), { maxZoom: 13 });
  else map.setView([38.3, 126.5], 7);
  renderMap();
}
// 프레임 크기가 나중에 바뀌면(Streamlit이 폭을 잡는 시점) 사용자가 지도를 만지기 전까지는 범위를 다시 맞춤
["mousedown", "wheel", "touchstart", "keydown"].forEach(ev => document.getElementById("map").addEventListener(ev, () => { S.touched = true; }, { passive: true }));
new ResizeObserver(() => { map.invalidateSize(); if (!S.touched && S.fit) fitView(); }).observe(document.getElementById("map"));

window.addEventListener("message", e => {
  const d = e.data;
  if (!d || d.type !== "streamlit:render") return;
  const args = d.args || {};
  const h = +args.height || 560;
  document.getElementById("wrap").style.height = h + "px";
  map.invalidateSize();
  load(args);
  send("streamlit:setFrameHeight", { height: h });
});
send("streamlit:componentReady", { apiVersion: 1 });
