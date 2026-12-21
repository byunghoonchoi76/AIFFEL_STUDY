"""상황판 지도 컴포넌트: MIL-STD-2525 부대 부호, 확대 수준별 제대 표시, 예하 묶음, 좌표 없는 부대 위치 추정.
milpdf 상황판(board.js) 방식을 따름. 라이브러리·배경지도는 vendor/ 에 동봉(인터넷 없이 동작)."""
from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_board = components.declare_component("iw_milboard", path=str(Path(__file__).parent))


def situation_board(units: list[dict], targets: list[dict] | None = None, estimates: list[dict] | None = None,
                    height: int = 580, key: str | None = None):
    """units: [{name, echelon, parent|parent_key, key, lat, lon, location_type, radius_m, aff}] (lat 없으면 추정 표시)
    targets: [{lat, lon, equipment_type, label, count, observed_at, unit_name, image_ref, title}]
    estimates: [{lat, lon, type_ko, reason}]"""
    return _board(units=units, targets=targets or [], estimates=estimates or [], height=height, key=key, default=None)
