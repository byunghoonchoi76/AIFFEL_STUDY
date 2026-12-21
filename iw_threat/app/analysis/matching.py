"""관측(영상 변화·텍스트 첩보) → 징후 지표 매칭."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime

from .catalog import Catalog, Grading, Threshold
from .change import Change
from ..taxonomy import match_keys
from .scoring import Evidence


def equip_ko(code: str) -> str:
    from ..taxonomy import name_ko
    return name_ko(code)


def _fmt(n: float) -> str:
    return f"{n:g}"


def _imagery_quote(ch: Change) -> str:
    q = (f"영상 판독 {equip_ko(ch.equipment_type)} 평시(중앙값) {_fmt(ch.baseline_level)}대 → "
         f"최근 {ch.recent_level}대 (+{_fmt(ch.delta)}대)")
    if ch.unit_key:
        base = "평시 대비 " + (f"{ch.ratio}배" if ch.ratio else "신규 출현")
        q += f" [식별 부대: {ch.unit_name}({ch.echelon or '제대 미상'}) {ch.dist_km}km, {base}]"
    return q


def match_imagery(changes: list[Change], catalog: Catalog, grading: Grading,
                  source_key: str = "IMINT:default") -> list[Evidence]:
    """규칙 매칭: 장비 분류가 지표에 속하고 증가량이 임계값 이상이면 충족."""
    rel, cred = grading.default_grade("IMINT")
    out: list[Evidence] = []
    for ind in catalog.indicator_defs().values():
        if not ind.equipment:
            continue
        for ch in changes:
            if not (match_keys(ch.equipment_type) & set(ind.equipment)):
                continue
            if ind.direction == "decrease":                 # 기지 이탈: 최근 평균이 평시 대비 크게 감소
                level = ch.departure_level
                drop = ch.baseline_level - level
                if not (ch.baseline_obs >= 3 and ch.baseline_level > 0 and drop >= 1):
                    continue
                ratio = drop / ch.baseline_level
                # 단계 판정: 약한 신호(weak~min) / 충족(min~strong) / 강한 징후(strong 이상)
                if ind.strong_drop_ratio is not None and ratio >= ind.strong_drop_ratio and drop >= max(1, ind.min_delta):
                    scale, tag = ind.strong_scale, f" — 대규모 이탈{(' (' + ind.strong_note + ')') if ind.strong_note else ''}"
                elif ratio >= ind.min_drop_ratio and drop >= max(1, ind.min_delta):
                    scale, tag = 1.0, ""
                elif ind.weak_drop_ratio is not None and ratio >= ind.weak_drop_ratio:
                    scale, tag = float(catalog.weak.get("scale", 0.5)), " — 약한 신호"
                else:
                    continue
                out.append(Evidence(
                    indicator_id=ind.id, source_type="IMINT", source_key=source_key, reliability=rel, credibility=cred,
                    observed_at=ch.latest_at, ref=f"targets:{ch.equipment_type}:{','.join(map(str, ch.refs))}",
                    quote=f"영상 판독 {equip_ko(ch.equipment_type)} 평시(중앙값) {_fmt(ch.baseline_level)} → 최근 {_fmt(level)} "
                          f"(기지 이탈률 {ratio:.0%}{tag})" + (f" [{ch.unit_name}]" if ch.unit_name else ""),
                    scale=scale, unit_key=ch.unit_key))
                continue
            th = catalog.threshold(ind, ch.echelon if ch.unit_key else None)
            # [임시 기준 — 전투서열 미적재 시] 지역 단위 변화는 평시 규모 대비 비율로 임계값 하한을 둔다.
            # 부대 기준선(unit_key)이 있으면 제대별 임계값을 그대로 쓴다.
            rel_frac = catalog.rel_delta_for(ch.equipment_type)
            if rel_frac and not ch.unit_key and ch.baseline_level > 0:
                rel_min = math.ceil(rel_frac * ch.baseline_level - 1e-9)
                if rel_min > th.min_delta:
                    th = Threshold(rel_min, th.min_ratio,
                                   f"지역 +{rel_min}대(평시 {_fmt(ch.baseline_level)}의 {rel_frac:.0%})")
            by_delta = ch.delta >= th.min_delta
            by_ratio = (th.min_ratio is not None and ch.ratio is not None and ch.ratio >= th.min_ratio
                        and ch.delta >= max(1, math.ceil(th.min_delta / 2)))
            # 판독 오차·평시 변동을 넘는 증가인지 (대규모 부대에서 수량 오차가 임계값보다 커지는 오탐 방지)
            significant = catalog.min_zscore is None or ch.zscore is None or ch.zscore >= catalog.min_zscore
            strong = (by_delta or by_ratio) and significant
            # [임시] 평시 관측이 1~2회뿐이면 평시 수준 자체가 불확실 → 강한 징후 대신 약한 신호
            few_base = (strong and catalog.strong_min_baseline_obs and not ch.unit_key
                        and 0 < ch.baseline_obs < catalog.strong_min_baseline_obs)
            if few_base:
                strong = False
            # 약한 신호: 임계값의 일정 비율 이상 + 평시 변동폭을 낮은 기준으로 넘는 증가 → 가중치를 낮춰 반영
            wk = catalog.weak
            weak = few_base or (not strong and wk and ch.delta >= max(1, math.ceil(th.min_delta * wk.get("fraction", 0.5)))
                    and (ch.zscore is None or ch.zscore >= wk.get("zscore", 2.0)
                         or (ch.persist_z or 0) >= wk.get("persist_zscore", 3.0))   # 반복 관측된 작은 증가
                    and len(ch.refs) >= wk.get("min_obs", 2))       # 약한 신호는 최근 2회 이상 관측돼야 (일회성 잡음 배제)
            # 평시 0에서 단 1회 관측된 신규 출현은 미확인(단일 영상 오탐 가능) → 약하게 반영
            single_new = strong and ch.baseline_level == 0 and len(ch.refs) < 2
            if strong or weak:
                out.append(Evidence(
                    indicator_id=ind.id, source_type="IMINT", source_key=source_key,
                    reliability=rel, credibility=cred, observed_at=ch.latest_at,
                    ref=f"targets:{ch.equipment_type}:{','.join(map(str, ch.refs))}",
                    quote=_imagery_quote(ch) + f" (기준 {th.basis}{f', 평시 관측 {ch.baseline_obs}회 — 약한 신호' if few_base else ', 약한 신호' if weak else (', 단일 관측 신규 출현 — 미확인' if single_new else '')})",
                    scale=1.0 if strong and not single_new else float(wk.get("scale", 0.5)), unit_key=ch.unit_key,
                ))
    return out


def sync_evidence(evidence: list[Evidence], catalog: Catalog, grading: Grading,
                  names: dict[str, str] | None = None) -> list[Evidence]:
    """동시성 지표: 같은 지표(약한 신호 포함)가 여러 부대에서 함께 식별되면 별도 근거로 추가.
    예) 보병사단 3개가 같은 시기에 야간 분산·위장 시작 → '다수 부대 동시 은밀 전개'."""
    rel, cred = grading.default_grade("IMINT")
    out = []
    for ind in catalog.indicator_defs().values():
        if not ind.sync_of:
            continue
        evs = [e for e in evidence if e.indicator_id == ind.sync_of and e.unit_key]
        units = sorted({e.unit_key for e in evs})
        if len(units) < max(ind.min_units, 2):
            continue
        label = ", ".join((names or {}).get(u, u) for u in units[:4])
        out.append(Evidence(
            indicator_id=ind.id, source_type="IMINT", source_key="IMINT:sync", reliability=rel, credibility=cred,
            observed_at=max(e.observed_at for e in evs), ref="sync:" + ",".join(units),
            quote=f"{len(units)}개 부대 동시 식별: {label}",
            scale=min(1.0, len(units) / (ind.min_units + 1)),
        ))
    return out


@dataclass
class ReportChunk:
    chunk_id: str
    text: str
    source_type: str
    source_key: str
    reliability: str
    credibility: int
    reported_at: datetime


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def quote_in_text(quote: str, text: str) -> bool:
    """LLM이 제시한 인용문이 원문에 실제로 있는지(공백 정규화 후 부분 문자열) 검사 — 환각 차단."""
    q = _norm(quote)
    return len(q) >= 4 and q in _norm(text)


_SENT_SPLIT = re.compile(r"(?<=[.!?。])\s+|\n+")


def expand_quote(quote: str, text: str, max_len: int = 160) -> str:
    """LLM 인용이 짧은 구절('공표했다' 등)이면 그 구절이 들어 있는 원문 문장 전체로 넓힘 — 근거 추적성 확보.
    원문에 그대로 있는 문장만 쓰므로 내용 변경 없음. 문장이 너무 길면 원래 구절 유지."""
    q = _norm(quote)
    for sent in _SENT_SPLIT.split(text):
        s = _norm(sent)
        if q and q in s:
            return s if len(s) <= max_len else q
    return q


def _overlap(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    return any(a[i:i + 6] in b for i in range(0, max(len(a) - 5, 1)))   # 6자 이상 연속 일치 = 같은 사실을 가리킴


def hits_to_evidence(chunk: ReportChunk, hits: list[dict], catalog: Catalog) -> list[Evidence]:
    """LLM 분류 결과 {indicator_id, quote} 검증 후 Evidence로 변환.
    같은 구절이 반대 징후로도 분류됐으면 그 반대 징후가 겨냥하는 긍정 지표 분류는 버림
    (예: '전차 상당수가 모형' → 기갑 집결이 아니라 모형 장비 식별)."""
    valid_ids = set(catalog.indicator_defs())
    counters = catalog.counters()
    valid = [h for h in hits if h.get("indicator_id") in valid_ids and quote_in_text(h.get("quote", ""), chunk.text)]
    counter_hits = [h for h in valid if h["indicator_id"] in counters]
    out = []
    for h in valid:
        iid, quote = h["indicator_id"], h["quote"]
        if iid not in counters and any(iid in counters[c["indicator_id"]].discounts and _overlap(quote, c["quote"])
                                       for c in counter_hits):
            continue
        out.append(Evidence(
            indicator_id=iid, source_type=chunk.source_type, source_key=chunk.source_key,
            reliability=chunk.reliability, credibility=chunk.credibility,
            observed_at=chunk.reported_at, ref=f"chunk:{chunk.chunk_id}", quote=expand_quote(quote, chunk.text),
        ))
    return out


def classification_prompt(chunk: ReportChunk, catalog: Catalog) -> tuple[str, str]:
    inds = "\n".join(
        f"- {i.id}: {i.name}" + (f" (관련: {', '.join(equip_ko(e) for e in i.equipment)})" if i.equipment else "")
        for i in catalog.indicator_defs().values()
    )
    system = (
        "너는 군 정보 분석 보조자다. 주어진 첩보 원문의 문장마다 아래 징후 지표에 해당하는지 판단한다.\n"
        "규칙:\n"
        "1. 원문의 각 문장을 빠짐없이 검토하고, 해당하는 지표를 모두 찾는다(한 원문에서 여러 개 가능).\n"
        "2. 원문에 명시된 사실만 사용한다. 추정·확대 해석 금지.\n"
        "3. quote는 해당 사실이 드러나는 문장 전체(주어·서술어 포함)를 원문에서 그대로 복사한다(글자 하나도 바꾸지 않음, 단어 하나만 인용 금지).\n"
        "4. 부정·반대 사실(모형·가짜 장비, 보급 없음, 통신 평시 수준, 복귀·종료 등)은 C_로 시작하는 반대 징후로 분류하고, "
        "같은 구절을 긍정 징후로 분류하지 않는다. 예) '전차 상당수가 모형' → C_DECOY (I_ARMOR_MASS 아님)\n"
        "5. 협박·위협 문구 게시, 허위 사실·가짜 공지 유포처럼 공포·혼란을 노린 내용은 사이버 공격과 함께 있더라도 I_PSYOP(심리전)으로도 분류한다. 예) '웹사이트를 변조해 최악을 각오하라는 협박 문구 게시' → I_CYBER_ATTACK과 I_PSYOP 모두\n"
        "6. 해당 지표가 없으면 hits를 빈 배열로 둔다.\n"
        f"징후 지표 목록:\n{inds}"
    )
    user = f"첩보 원문:\n\"\"\"\n{chunk.text}\n\"\"\"\n\nJSON으로 답하라: {{\"hits\": [{{\"indicator_id\": str, \"quote\": str}}]}}"
    return system, user
