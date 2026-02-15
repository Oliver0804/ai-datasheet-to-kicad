"""Parse extracted tables to identify and structure pinout data."""

from __future__ import annotations

import re

from llmediter.core.models import PinInfo, PinType, TableData


# Common column header patterns for pinout tables
_PIN_NUM_PATTERN = re.compile(r"pin\s*(num|no|#|number)", re.IGNORECASE)
_PIN_NAME_PATTERN = re.compile(r"(pin\s*)?name|signal|function|symbol", re.IGNORECASE)
_PIN_TYPE_PATTERN = re.compile(r"type|direction|i/o|io", re.IGNORECASE)
_PIN_DESC_PATTERN = re.compile(r"description|desc|note|comment", re.IGNORECASE)

# Map common type strings to PinType enum
_TYPE_MAP: dict[str, PinType] = {
    "i": PinType.INPUT,
    "in": PinType.INPUT,
    "input": PinType.INPUT,
    "o": PinType.OUTPUT,
    "out": PinType.OUTPUT,
    "output": PinType.OUTPUT,
    "io": PinType.BIDIRECTIONAL,
    "i/o": PinType.BIDIRECTIONAL,
    "bi": PinType.BIDIRECTIONAL,
    "bidirectional": PinType.BIDIRECTIONAL,
    "power": PinType.POWER_IN,
    "pwr": PinType.POWER_IN,
    "supply": PinType.POWER_IN,
    "vcc": PinType.POWER_IN,
    "vdd": PinType.POWER_IN,
    "gnd": PinType.POWER_IN,
    "ground": PinType.POWER_IN,
    "passive": PinType.PASSIVE,
    "nc": PinType.NO_CONNECT,
    "no connect": PinType.NO_CONNECT,
    "tri-state": PinType.TRI_STATE,
    "tristate": PinType.TRI_STATE,
    "open drain": PinType.OPEN_COLLECTOR,
    "open collector": PinType.OPEN_COLLECTOR,
}


def find_pinout_table(tables: list[TableData]) -> TableData | None:
    """Find the table most likely to be a pinout table."""
    best: TableData | None = None
    best_score = 0

    for table in tables:
        score = _score_pinout_table(table)
        if score > best_score:
            best_score = score
            best = table

    return best if best_score >= 2 else None


def parse_pinout_table(table: TableData) -> list[PinInfo]:
    """Extract PinInfo list from a pinout table."""
    col_map = _identify_columns(table.headers)

    if col_map.get("number") is None and col_map.get("name") is None:
        return []

    pins: list[PinInfo] = []
    for row in table.rows:
        num_idx = col_map.get("number")
        name_idx = col_map.get("name")
        type_idx = col_map.get("type")
        desc_idx = col_map.get("description")

        number = _safe_get(row, num_idx, "").strip()
        name = _safe_get(row, name_idx, "").strip()

        if not number and not name:
            continue

        if not number:
            number = name
        if not name:
            name = f"Pin_{number}"

        type_str = _safe_get(row, type_idx, "").strip().lower()
        pin_type = _TYPE_MAP.get(type_str, PinType.UNSPECIFIED)

        # Infer power pins from name
        if pin_type == PinType.UNSPECIFIED:
            pin_type = _infer_type_from_name(name)

        description = _safe_get(row, desc_idx, "").strip()

        pins.append(PinInfo(
            number=number,
            name=name,
            pin_type=pin_type,
            description=description,
        ))

    return pins


def _score_pinout_table(table: TableData) -> int:
    """Score how likely a table is a pinout table (higher = more likely)."""
    score = 0
    for header in table.headers:
        h = header.lower()
        if _PIN_NUM_PATTERN.search(h):
            score += 2
        if _PIN_NAME_PATTERN.search(h):
            score += 2
        if _PIN_TYPE_PATTERN.search(h):
            score += 1
    if len(table.rows) >= 4:
        score += 1
    return score


def _identify_columns(headers: list[str]) -> dict[str, int | None]:
    """Map semantic column roles to indices."""
    result: dict[str, int | None] = {
        "number": None,
        "name": None,
        "type": None,
        "description": None,
    }
    for i, header in enumerate(headers):
        h = header.lower()
        if _PIN_NUM_PATTERN.search(h) and result["number"] is None:
            result["number"] = i
        elif _PIN_NAME_PATTERN.search(h) and result["name"] is None:
            result["name"] = i
        elif _PIN_TYPE_PATTERN.search(h) and result["type"] is None:
            result["type"] = i
        elif _PIN_DESC_PATTERN.search(h) and result["description"] is None:
            result["description"] = i
    return result


def _infer_type_from_name(name: str) -> PinType:
    """Infer pin type from common pin names."""
    upper = name.upper()
    if upper in ("VCC", "VDD", "VDDIO", "AVDD", "DVDD", "V+"):
        return PinType.POWER_IN
    if upper in ("GND", "VSS", "AGND", "DGND", "V-"):
        return PinType.POWER_IN
    if upper in ("NC", "N/C", "DNC"):
        return PinType.NO_CONNECT
    return PinType.UNSPECIFIED


def _safe_get(row: list[str], index: int | None, default: str) -> str:
    if index is None or index >= len(row):
        return default
    return row[index] or default
