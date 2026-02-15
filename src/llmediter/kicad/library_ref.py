"""Search KiCad standard library for reference footprints and symbols."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from llmediter.core.models import PackageFamily

logger = logging.getLogger(__name__)

# Common KiCad library locations by platform
_KICAD_LIB_PATHS = [
    # macOS
    Path("/Applications/KiCad/KiCad.app/Contents/SharedSupport"),
    # Linux
    Path("/usr/share/kicad"),
    Path("/usr/local/share/kicad"),
    # Windows
    Path("C:/Program Files/KiCad/share/kicad"),
]

# Package family → KiCad library directory mapping
_FAMILY_TO_FP_DIR: dict[str, list[str]] = {
    "QFN": ["Package_DFN_QFN.pretty"],
    "DFN": ["Package_DFN_QFN.pretty"],
    "SOIC": ["Package_SO.pretty"],
    "SOP": ["Package_SO.pretty"],
    "SSOP": ["Package_SO.pretty"],
    "TSSOP": ["Package_SO.pretty"],
    "MSOP": ["Package_SO.pretty"],
    "QFP": ["Package_QFP.pretty"],
    "LQFP": ["Package_QFP.pretty"],
    "TQFP": ["Package_QFP.pretty"],
    "BGA": ["Package_BGA.pretty"],
    "WLP": ["Package_CSP.pretty", "Package_BGA.pretty"],
    "CSP": ["Package_CSP.pretty"],
    "SOT": ["Package_TO_SOT_SMD.pretty"],
    "SOD": ["Package_TO_SOT_SMD.pretty"],
    "DIP": ["Package_DIP.pretty"],
    "SIP": ["Package_SIP.pretty"],
    "TO": ["Package_TO_SOT_THT.pretty", "Package_TO_SOT_SMD.pretty"],
    "PLCC": ["Package_LCC.pretty"],
}


@dataclass
class FootprintRef:
    """Reference footprint from KiCad standard library."""

    name: str
    path: str
    pin_count: int | None = None
    body_width_mm: float | None = None
    body_height_mm: float | None = None
    pitch_mm: float | None = None
    ep_width_mm: float | None = None
    ep_height_mm: float | None = None


def find_kicad_library() -> Path | None:
    """Find the KiCad standard library path on this system."""
    for base in _KICAD_LIB_PATHS:
        fp_dir = base / "footprints"
        if fp_dir.exists():
            return base
    return None


def search_reference_footprints(
    family: PackageFamily,
    pin_count: int | None = None,
    max_results: int = 5,
) -> list[FootprintRef]:
    """Search KiCad standard library for similar footprints.

    Parses dimensions from the filename convention, e.g.:
    QFN-32-1EP_5x5mm_P0.5mm_EP3.35x3.35mm.kicad_mod
    """
    base = find_kicad_library()
    if not base:
        return []

    fp_base = base / "footprints"
    dirs = _FAMILY_TO_FP_DIR.get(family.value, [])
    if not dirs:
        return []

    results: list[FootprintRef] = []

    for dir_name in dirs:
        fp_dir = fp_base / dir_name
        if not fp_dir.exists():
            continue

        for fp_file in fp_dir.glob("*.kicad_mod"):
            ref = _parse_footprint_filename(fp_file)
            if ref is None:
                continue

            # Filter by pin count if specified
            if pin_count and ref.pin_count:
                if abs(ref.pin_count - pin_count) > 4:
                    continue

            results.append(ref)

    # Sort by pin count similarity
    if pin_count:
        results.sort(key=lambda r: abs((r.pin_count or 0) - pin_count))

    return results[:max_results]


def get_reference_summary(
    family: PackageFamily,
    pin_count: int | None = None,
) -> str:
    """Get a text summary of reference footprints for AI context.

    Returns a brief description of similar KiCad library footprints
    that can be included in AI prompts for better accuracy.
    """
    refs = search_reference_footprints(family, pin_count, max_results=3)
    if not refs:
        return ""

    lines = [f"Reference footprints from KiCad standard library ({family.value}):"]
    for ref in refs:
        parts = [f"  - {ref.name}"]
        if ref.body_width_mm and ref.body_height_mm:
            parts.append(f"body={ref.body_width_mm}x{ref.body_height_mm}mm")
        if ref.pitch_mm:
            parts.append(f"pitch={ref.pitch_mm}mm")
        if ref.ep_width_mm and ref.ep_height_mm:
            parts.append(f"EP={ref.ep_width_mm}x{ref.ep_height_mm}mm")
        if ref.pin_count:
            parts.append(f"pins={ref.pin_count}")
        lines.append(", ".join(parts))

    return "\n".join(lines)


def _parse_footprint_filename(fp_path: Path) -> FootprintRef | None:
    """Parse dimensions from KiCad footprint filename convention."""
    name = fp_path.stem

    ref = FootprintRef(name=name, path=str(fp_path))

    # Extract pin count: e.g. QFN-32, SOIC-8, LQFP-48
    pin_match = re.search(r"[_-](\d+)(?:[_-]|$)", name)
    if pin_match:
        ref.pin_count = int(pin_match.group(1))

    # Extract body size: e.g. 5x5mm, 3x3mm, 7x7mm
    body_match = re.search(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)mm", name)
    if body_match:
        ref.body_width_mm = float(body_match.group(1))
        ref.body_height_mm = float(body_match.group(2))

    # Extract pitch: e.g. P0.5mm, P0.65mm
    pitch_match = re.search(r"P(\d+(?:\.\d+)?)mm", name)
    if pitch_match:
        ref.pitch_mm = float(pitch_match.group(1))

    # Extract exposed pad: e.g. EP3.35x3.35mm
    ep_match = re.search(r"EP(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)mm", name)
    if ep_match:
        ref.ep_width_mm = float(ep_match.group(1))
        ref.ep_height_mm = float(ep_match.group(2))

    return ref
