"""텔레픽스 영상 판독 입력 양식(엑셀) 생성.

  python telepix_read_template.py ~/imagery_telepix            # _inventory/inventory.csv 를 읽어 영상 목록을 채운 양식
  python telepix_read_template.py --blank 판독입력_양식.xlsx      # 영상 목록 없이 빈 양식

출력: <root>/_inventory/판독입력.xlsx  (MS-C931 안에만 둔다)
판독이 끝나면 telepix_to_targets.py 로 시스템 표적 입력(targets.json)으로 변환한다."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

# 코드, 분류, 한글명 — 시스템 equipment_type 과 동일 (app/taxonomy.py, config/classes.yaml)
CODES = [
    ("patrol_boat", "해군", "경비정"),
    ("fast_attack_craft", "해군", "고속정·어뢰정"),
    ("missile_boat", "해군", "유도탄정"),
    ("landing_craft", "해군", "상륙정"),
    ("hovercraft", "해군", "공기부양정"),
    ("submarine", "해군", "잠수함정"),
    ("semi_submersible", "해군", "반잠수정·특수전 선박"),
    ("support_ship", "해군", "지원함·수송선"),
    ("fighter", "항공", "전투기"),
    ("bomber", "항공", "폭격기"),
    ("transport_aircraft", "항공", "수송기"),
    ("aircraft_an2", "항공", "AN-2 경수송기"),
    ("helicopter", "항공", "헬기"),
    ("uav", "항공", "무인기"),
    ("tank", "지상", "전차"),
    ("apc", "지상", "장갑차"),
    ("artillery", "지상", "야포"),
    ("mlrs", "지상", "방사포"),
    ("truck", "지상", "트럭"),
    ("fuel_truck", "지상", "유류차"),
    ("sam", "방공", "지대공미사일"),
    ("aaa", "방공", "대공포"),
    ("radar", "방공", "레이더"),
    ("harts@occupied", "시설", "갱도포병진지(점유)"),
    ("ugf_entrance@activity", "시설", "지하시설 입구(활동)"),
    ("supply_point", "시설", "보급소·적재장"),
    ("decoy", "기만", "기만체(모형)"),
    ("camouflaged", "기만", "위장 표적"),
]
CONF = ["확실", "추정", "의심"]
STATE = ["정박·주기", "이동 중", "정비·건조", "위장·은폐", "기만 의심"]
SITE_KO = {"chodo": "초도", "goampo": "고암포", "gwail": "과일", "haeju": "해주", "sagot": "사곶", "taetan": "태탄"}

HEAD = PatternFill("solid", fgColor="1F3A5F")
SUB = PatternFill("solid", fgColor="EEF2F7")
INPUT = PatternFill("solid", fgColor="FFF8E1")
GREY = Font(color="888888")
THIN = Border(*(Side(style="thin", color="C9D1DC"),) * 4)


def _head(ws, cols, widths):
    for i, (c, w) in enumerate(zip(cols, widths), 1):
        cell = ws.cell(1, i, c)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEAD
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[cell.column_letter].width = w
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"


def pick_images(rows: list[dict]) -> list[dict]:
    """같은 촬영(지역+시각)의 조각 중 가장 넓은 것 하나만 판독 대상으로 표시."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["site"], r["acquired"][:13])].append(r)
    out = []
    for g in groups.values():
        def area(r):
            try:
                w, h = map(float, r["extent_km"].split("x"))
                return w * h
            except ValueError:
                return 0
        g.sort(key=area, reverse=True)
        for i, r in enumerate(g):
            cloud = float(r["cloud_percent"] or 0)
            va = float(r["view_angle"] or 0)
            note = []
            if i:
                note.append("같은 촬영의 조각")
            if cloud > 20:
                note.append(f"운량 {cloud:g}%")
            if area(r) < 15:
                note.append("범위 작음")
            if va > 30:
                note.append("경사 30° 초과 — 수량만 판독")
            r["_target"] = "Y" if not (i or cloud > 20 or area(r) < 15) else "N"
            r["_note"] = ", ".join(note)
            out.append(r)
    return sorted(out, key=lambda r: (r["site"], r["acquired"]))


def build(rows: list[dict], out: Path):
    wb = Workbook()

    # ---- 안내
    ws = wb.active
    ws.title = "안내"
    lines = [
        ("영상 판독 입력 양식", True),
        ("", False),
        ("1. '영상목록' 시트에서 판독대상 = Y 인 영상을 엽니다. (같은 촬영의 조각·구름 낀 영상은 N)", False),
        ("2. '판독입력' 시트에 영상 한 장 × 표적 종류 한 가지당 한 줄로 적습니다.", False),
        ("   - 영상ID: 영상목록의 영상ID를 그대로 복사 (지역·촬영일시는 자동으로 붙습니다)", False),
        ("   - 표적 코드: 목록에서 선택. 없는 종류는 비고에 적고 코드는 비워 둡니다.", False),
        ("   - 수량: 보이는 대수. 0대도 적습니다(예: 공기부양정 0) — '없음'도 변화 판단의 근거입니다.", False),
        ("   - 확신도: 확실 / 추정 / 의심.  '의심'은 시스템 입력에서 기본 제외됩니다.", False),
        ("   - 위도·경도: 선택. 표적 군집 중심. 비우면 영상 중심으로 처리합니다.", False),
        ("   - 기만 의심: 모형·위장으로 보이면 Y (시스템에서 반대 징후로 반영)", False),
        ("3. 같은 지역은 같은 범위를 기준으로 날짜마다 빠짐없이 판독해야 변화 비교가 됩니다.", False),
        ("4. 끝나면 MS-C931에서:  python telepix_to_targets.py 판독입력.xlsx", False),
        ("", False),
        ("보안: 이 파일과 영상은 MS-C931 안에만 둡니다. 레포·메신저·클라우드에 올리지 않습니다.", True),
    ]
    for i, (t, b) in enumerate(lines, 1):
        ws.cell(i, 1, t).font = Font(bold=b, size=14 if i == 1 else 11, color="B00020" if t.startswith("보안") else None)
    ws.column_dimensions["A"].width = 110

    # ---- 코드표
    wc = wb.create_sheet("코드표")
    _head(wc, ["표적 코드", "분류", "한글명"], [26, 10, 26])
    for i, c in enumerate(CODES, 2):
        for j, v in enumerate(c, 1):
            wc.cell(i, j, v).border = THIN
    n_code = len(CODES) + 1
    wc.cell(1, 5, "확신도").font = Font(bold=True)
    for i, v in enumerate(CONF, 2):
        wc.cell(i, 5, v)
    wc.cell(1, 6, "상태").font = Font(bold=True)
    for i, v in enumerate(STATE, 2):
        wc.cell(i, 6, v)

    # ---- 영상목록
    wl = wb.create_sheet("영상목록")
    cols = ["영상ID", "지역", "촬영일시(UTC)", "위성", "gsd(m)", "운량%", "경사°", "범위(km)", "판독대상", "비고", "판독 완료"]
    _head(wl, cols, [34, 8, 18, 14, 8, 8, 8, 10, 9, 30, 10])
    rows = pick_images(rows)
    for i, r in enumerate(rows, 2):
        vals = [r["id"], r.get("site_ko") or SITE_KO.get(r["site"], r["site"]), r["acquired"][:16].replace("T", " "),
                r["item_type"], r["gsd"], r["cloud_percent"], r["view_angle"], r["extent_km"], r["_target"], r["_note"], ""]
        for j, v in enumerate(vals, 1):
            c = wl.cell(i, j, v)
            c.border = THIN
            if r["_target"] == "N":
                c.font = GREY
        wl.cell(i, 11).fill = INPUT
    n_img = max(len(rows) + 1, 2)
    dv_done = DataValidation(type="list", formula1='"O"', allow_blank=True)
    wl.add_data_validation(dv_done)
    dv_done.add(f"K2:K{n_img + 50}")
    wl.auto_filter.ref = f"A1:K{n_img}"

    # ---- 판독입력
    wi = wb.create_sheet("판독입력")
    cols = ["영상ID", "지역", "촬영일시(UTC)", "표적 코드", "한글명", "수량", "상태", "확신도",
            "위도(선택)", "경도(선택)", "기만 의심(Y)", "판독자", "판독일", "비고"]
    _head(wi, cols, [34, 8, 18, 22, 18, 7, 11, 8, 11, 11, 10, 9, 11, 30])
    N = 600
    for i in range(2, N + 2):
        wi.cell(i, 2, f'=IFERROR(VLOOKUP($A{i},영상목록!$A:$C,2,FALSE),"")').font = GREY
        wi.cell(i, 3, f'=IFERROR(VLOOKUP($A{i},영상목록!$A:$C,3,FALSE),"")').font = GREY
        wi.cell(i, 5, f'=IFERROR(VLOOKUP($D{i},코드표!$A:$C,3,FALSE),"")').font = GREY
        for j in (1, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14):
            wi.cell(i, j).fill = INPUT
    for rng, f in [(f"A2:A{N+1}", f"=영상목록!$A$2:$A${n_img}"), (f"D2:D{N+1}", f"=코드표!$A$2:$A${n_code}"),
                   (f"G2:G{N+1}", f"=코드표!$F$2:$F${len(STATE)+1}"), (f"H2:H{N+1}", f"=코드표!$E$2:$E${len(CONF)+1}"),
                   (f"K2:K{N+1}", '"Y"')]:
        dv = DataValidation(type="list", formula1=f, allow_blank=True)
        wi.add_data_validation(dv)
        dv.add(rng)
    dvn = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0", allow_blank=True,
                         error="수량은 0 이상의 정수", showErrorMessage=True)
    wi.add_data_validation(dvn)
    dvn.add(f"F2:F{N+1}")
    wi.cell(2, 14, "예) 부두 동측 계류 — 이 줄은 지우고 쓰세요").font = GREY

    wb.move_sheet("판독입력", offset=-2)
    wb.save(out)
    return len(rows), sum(r["_target"] == "Y" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument("--blank", type=Path, help="영상 목록 없는 빈 양식 경로")
    a = ap.parse_args()
    if a.blank:
        build([], a.blank)
        print("저장:", a.blank)
        return
    root = a.root.expanduser().resolve()
    inv = root / "_inventory" / "inventory.csv"
    rows = list(csv.DictReader(inv.open(encoding="utf-8-sig")))
    out = root / "_inventory" / "판독입력.xlsx"
    n, y = build(rows, out)
    print(f"영상 {n}장 중 판독대상 {y}장 · 저장: {out}")


if __name__ == "__main__":
    main()
