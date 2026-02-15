"""Footprint (.kicad_mod) generator for all SMD package families."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from llmediter.core.models import (
    ComponentData,
    PackageFamily,
    PadInfo,
    PadShape,
    PadType,
)
from llmediter.generators.ipc_rules import calculate_land_pattern, DENSITY_NOMINAL
from llmediter.generators.templates import format_footprint


@dataclass
class FootprintTuning:
    """Interactive footprint tuning values for fine adjustment."""

    all_pad_scale: float = 1.0
    per_pad_scale: dict[str, float] = field(default_factory=dict)
    silk_scale: float = 1.0
    fab_scale: float = 1.0
    courtyard_scale: float = 1.0


def _clamp_scale(value: float, min_value: float = 0.2, max_value: float = 5.0) -> float:
    return max(min_value, min(max_value, float(value)))


def normalize_tuning(tuning: FootprintTuning | None) -> FootprintTuning:
    """Return a safe tuning object with bounded scales."""
    if tuning is None:
        return FootprintTuning()
    return FootprintTuning(
        all_pad_scale=_clamp_scale(tuning.all_pad_scale),
        per_pad_scale={
            str(num): _clamp_scale(scale)
            for num, scale in tuning.per_pad_scale.items()
            if scale and scale > 0
        },
        silk_scale=_clamp_scale(tuning.silk_scale),
        fab_scale=_clamp_scale(tuning.fab_scale),
        courtyard_scale=_clamp_scale(tuning.courtyard_scale),
    )


def build_component_with_pads(
    component: ComponentData, tuning: FootprintTuning | None = None
) -> ComponentData:
    """Return a copy of component with generated pads populated."""
    normalized = normalize_tuning(tuning)
    pads = _calculate_pads(component)
    pads = _apply_pad_tuning(pads, normalized)
    return component.model_copy(update={"pads": pads})


def generate_footprint(
    component: ComponentData,
    output_dir: str,
    tuning: FootprintTuning | None = None,
) -> str:
    """Generate a .kicad_mod file. Returns the output file path."""
    normalized = normalize_tuning(tuning)
    component_with_pads = build_component_with_pads(component, normalized)
    pads = component_with_pads.pads

    land = calculate_land_pattern(
        component_with_pads.dimensions, component_with_pads.package_family, DENSITY_NOMINAL
    )

    body_w = component_with_pads.dimensions.body_width
    body_h = component_with_pads.dimensions.body_height

    # For BGA/WLP/CSP: cross-validate body dimensions against pad grid extent
    if component_with_pads.package_family in (
        PackageFamily.BGA,
        PackageFamily.WLP,
        PackageFamily.CSP,
    ):
        body_w, body_h = _validate_bga_body_dims(pads, body_w, body_h)

    content = format_footprint(
        name=component_with_pads.package_type,
        pads=pads,
        body_width=body_w,
        body_height=body_h,
        courtyard_margin=land.courtyard_margin,
        silk_scale=normalized.silk_scale,
        fab_scale=normalized.fab_scale,
        courtyard_scale=normalized.courtyard_scale,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    filename = component_with_pads.part_number or component_with_pads.package_type
    file_path = output_path / f"{filename}.kicad_mod"
    file_path.write_text(content, encoding="utf-8")

    return str(file_path)


def _apply_pad_tuning(pads: list[PadInfo], tuning: FootprintTuning) -> list[PadInfo]:
    """Apply global and per-pad scaling to generated pads."""
    tuned: list[PadInfo] = []
    for pad in pads:
        per_scale = tuning.per_pad_scale.get(pad.number, 1.0)
        scale = _clamp_scale(tuning.all_pad_scale * per_scale)
        tuned.append(pad.model_copy(update={
            "width": round(pad.width * scale, 4),
            "height": round(pad.height * scale, 4),
        }))
    return tuned


def _calculate_pads(component: ComponentData) -> list[PadInfo]:
    """Calculate pad positions based on package family."""
    family = component.package_family

    if family in (PackageFamily.QFN, PackageFamily.DFN):
        return _calculate_qfn_pads(component)
    elif family in (
        PackageFamily.SOIC, PackageFamily.SOP, PackageFamily.SSOP,
        PackageFamily.TSSOP, PackageFamily.MSOP, PackageFamily.SOT,
        PackageFamily.SOD,
    ):
        return _calculate_dual_row_pads(component)
    elif family in (
        PackageFamily.QFP, PackageFamily.LQFP, PackageFamily.TQFP,
        PackageFamily.PLCC,
    ):
        return _calculate_quad_pads(component)
    elif family in (PackageFamily.BGA, PackageFamily.WLP, PackageFamily.CSP):
        return _calculate_bga_pads(component)
    elif family == PackageFamily.DIP:
        return _calculate_dip_pads(component)
    elif family == PackageFamily.SIP:
        return _calculate_sip_pads(component)
    elif family == PackageFamily.TO:
        return _calculate_to_pads(component)
    else:
        return _calculate_dual_row_pads(component)


def _calculate_qfn_pads(component: ComponentData) -> list[PadInfo]:
    """QFN/DFN: pads on all 4 sides + optional thermal pad."""
    dims = component.dimensions
    land = calculate_land_pattern(dims, component.package_family)

    lead_count = dims.lead_count
    pins_per_side = lead_count // 4
    pitch = dims.lead_pitch or 0.5
    pad_w = land.pad_width
    pad_h = land.pad_height

    # Pad center distance from origin
    span = dims.body_width / 2

    pads: list[PadInfo] = []
    pin_num = 1

    # Bottom side (left to right)
    start_x = -(pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(start_x + i * pitch, 4),
            y=round(span, 4),
            width=pad_w,
            height=pad_h,
        ))
        pin_num += 1

    # Right side (bottom to top)
    start_y = (pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(span, 4),
            y=round(start_y - i * pitch, 4),
            width=pad_h,
            height=pad_w,
        ))
        pin_num += 1

    # Top side (right to left)
    start_x = (pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(start_x - i * pitch, 4),
            y=round(-span, 4),
            width=pad_w,
            height=pad_h,
        ))
        pin_num += 1

    # Left side (top to bottom)
    start_y = -(pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(-span, 4),
            y=round(start_y + i * pitch, 4),
            width=pad_h,
            height=pad_w,
        ))
        pin_num += 1

    # Thermal pad (exposed pad)
    if dims.thermal_pad_width and dims.thermal_pad_height:
        pads.append(PadInfo(
            number=str(pin_num),
            x=0.0,
            y=0.0,
            width=dims.thermal_pad_width,
            height=dims.thermal_pad_height,
            shape=PadShape.ROUNDRECT,
            roundrect_ratio=0.1,
            layers=["F.Cu", "F.Paste", "F.Mask"],
        ))

    return pads


def _calculate_dual_row_pads(component: ComponentData) -> list[PadInfo]:
    """SOIC/SOP/SSOP/TSSOP/SOT: pads on 2 sides."""
    dims = component.dimensions
    land = calculate_land_pattern(dims, component.package_family)

    lead_count = dims.lead_count
    pins_per_side = lead_count // 2
    pitch = dims.lead_pitch or 1.27
    pad_w = land.pad_width
    pad_h = land.pad_height

    # Pad center distance from origin (half of span)
    span_y = dims.body_width / 2 + pad_h / 2 - 0.1

    pads: list[PadInfo] = []
    pin_num = 1

    # Left side (top to bottom): pins 1 to N/2
    start_y = -(pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(-span_y, 4),
            y=round(start_y + i * pitch, 4),
            width=pad_h,
            height=pad_w,
        ))
        pin_num += 1

    # Right side (bottom to top): pins N/2+1 to N
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(span_y, 4),
            y=round(-start_y - i * pitch, 4),
            width=pad_h,
            height=pad_w,
        ))
        pin_num += 1

    return pads


def _calculate_quad_pads(component: ComponentData) -> list[PadInfo]:
    """QFP/LQFP/TQFP: pads on all 4 sides, gull-wing leads."""
    dims = component.dimensions
    land = calculate_land_pattern(dims, component.package_family)

    lead_count = dims.lead_count
    pins_per_side = lead_count // 4
    pitch = dims.lead_pitch or 0.5
    pad_w = land.pad_width
    pad_h = land.pad_height

    span_x = dims.body_width / 2 + pad_h / 2
    span_y = dims.body_height / 2 + pad_h / 2

    pads: list[PadInfo] = []
    pin_num = 1

    # Left side (top to bottom)
    start = -(pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(-span_x, 4),
            y=round(start + i * pitch, 4),
            width=pad_h,
            height=pad_w,
        ))
        pin_num += 1

    # Bottom side (left to right)
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(start + i * pitch, 4),
            y=round(span_y, 4),
            width=pad_w,
            height=pad_h,
        ))
        pin_num += 1

    # Right side (bottom to top)
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(span_x, 4),
            y=round(-start - i * pitch, 4),
            width=pad_h,
            height=pad_w,
        ))
        pin_num += 1

    # Top side (right to left)
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(-start - i * pitch, 4),
            y=round(-span_y, 4),
            width=pad_w,
            height=pad_h,
        ))
        pin_num += 1

    return pads


def _calculate_bga_pads(component: ComponentData) -> list[PadInfo]:
    """BGA/WLP/CSP: ball grid array with row/column naming.

    Infers the actual grid layout from AI-extracted pin names (e.g. A1, B3)
    to handle non-square grids and depopulated positions correctly.
    Falls back to best-fit rectangular grid if pin names aren't parseable.
    """
    dims = component.dimensions
    lead_count = dims.lead_count
    pitch = dims.lead_pitch or (0.4 if component.package_family == PackageFamily.WLP else 0.8)
    ball_diameter = dims.lead_width or (0.25 if component.package_family == PackageFamily.WLP else 0.4)

    # Try to infer grid from pin names (e.g. "A1", "B3", "E6")
    occupied = _parse_bga_pin_positions(component.pins)

    if occupied:
        # Determine grid bounds from actual pin positions
        max_row = max(r for r, _ in occupied)
        max_col = max(c for _, c in occupied)
        num_rows = max_row + 1
        num_cols = max_col + 1
    else:
        # Fallback: find best rectangular fit
        num_rows, num_cols = _best_rect_grid(lead_count)
        # Fill all positions
        occupied = {(r, c) for r in range(num_rows) for c in range(num_cols)}
        # Trim excess from last row if needed
        if num_rows * num_cols > lead_count:
            excess = num_rows * num_cols - lead_count
            for c in range(num_cols - 1, num_cols - 1 - excess, -1):
                occupied.discard((num_rows - 1, c))

    start_x = -(num_cols - 1) * pitch / 2
    start_y = -(num_rows - 1) * pitch / 2

    pads: list[PadInfo] = []
    for row in range(num_rows):
        row_letter = chr(ord("A") + row)
        # Skip 'I' and 'O' in BGA naming convention (avoid confusion with 1 and 0)
        if row_letter in ("I", "O"):
            row_letter = chr(ord("A") + row + 1)
        for col in range(num_cols):
            if (row, col) not in occupied:
                continue
            pads.append(PadInfo(
                number=f"{row_letter}{col + 1}",
                x=round(start_x + col * pitch, 4),
                y=round(start_y + row * pitch, 4),
                width=ball_diameter,
                height=ball_diameter,
                shape=PadShape.CIRCLE,
            ))

    return pads


def _validate_bga_body_dims(
    pads: list[PadInfo], body_w: float, body_h: float
) -> tuple[float, float]:
    """Cross-validate BGA/WLP body dimensions against pad grid extent.

    Only swaps when the current assignment clearly fails but swapping fixes it.
    Also counts unique X/Y pad positions to infer grid columns vs rows.
    """
    if not pads:
        return body_w, body_h

    # Count grid columns (unique X) and rows (unique Y)
    unique_x = len(set(round(p.x, 3) for p in pads))
    unique_y = len(set(round(p.y, 3) for p in pads))

    # If grid is non-square, body aspect ratio should match grid aspect ratio
    # Grid with more columns (unique_x > unique_y) → body_w should be >= body_h
    if unique_x != unique_y and abs(body_w - body_h) > 0.05:
        grid_wider = unique_x > unique_y
        body_wider = body_w > body_h
        if grid_wider != body_wider:
            return body_h, body_w

    return body_w, body_h


def _parse_bga_pin_positions(pins: list) -> set[tuple[int, int]]:
    """Parse BGA-style pin names (A1, B3, E6) to (row, col) positions.

    Returns a set of (row_index, col_index) tuples, or empty set if
    pin names don't follow BGA naming convention.
    """
    import re

    bga_pattern = re.compile(r"^([A-Z])(\d+)$")
    positions: set[tuple[int, int]] = set()
    parsed_count = 0

    for pin in pins:
        name = pin.number if hasattr(pin, "number") else str(pin)
        m = bga_pattern.match(name.strip().upper())
        if m:
            row_letter = m.group(1)
            col_num = int(m.group(2))
            row_idx = ord(row_letter) - ord("A")
            col_idx = col_num - 1  # 0-indexed
            positions.add((row_idx, col_idx))
            parsed_count += 1

    # Only use parsed positions if majority of pins matched
    if parsed_count < len(pins) * 0.5:
        return set()

    return positions


def _best_rect_grid(n: int) -> tuple[int, int]:
    """Find the best rectangular grid (rows, cols) for n pads.

    Prefers grids close to square. Returns (rows, cols) where rows <= cols.
    """
    best_rows, best_cols = 1, n
    best_diff = n - 1

    for rows in range(1, int(np.sqrt(n)) + 2):
        cols = int(np.ceil(n / rows))
        if rows * cols >= n and abs(rows - cols) < best_diff:
            best_diff = abs(rows - cols)
            best_rows, best_cols = rows, cols

    return best_rows, best_cols


def _calculate_dip_pads(component: ComponentData) -> list[PadInfo]:
    """DIP/PDIP: through-hole dual inline pads."""
    dims = component.dimensions
    lead_count = dims.lead_count
    pins_per_side = lead_count // 2
    pitch = dims.lead_pitch or 2.54  # 100 mil standard
    hole_diameter = dims.lead_width or 0.8
    pad_diameter = hole_diameter + 0.6  # annular ring

    # Row spacing: typically body_width or 7.62mm (300 mil) / 15.24mm (600 mil)
    row_spacing = dims.body_width or 7.62

    pads: list[PadInfo] = []
    pin_num = 1

    # Left column (top to bottom): pins 1 to N/2
    start_y = -(pins_per_side - 1) * pitch / 2
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(-row_spacing / 2, 4),
            y=round(start_y + i * pitch, 4),
            width=pad_diameter,
            height=pad_diameter,
            shape=PadShape.CIRCLE,
            pad_type=PadType.THT,
            layers=["*.Cu", "*.Mask"],
        ))
        pin_num += 1

    # Right column (bottom to top): pins N/2+1 to N
    for i in range(pins_per_side):
        pads.append(PadInfo(
            number=str(pin_num),
            x=round(row_spacing / 2, 4),
            y=round(-start_y - i * pitch, 4),
            width=pad_diameter,
            height=pad_diameter,
            shape=PadShape.CIRCLE,
            pad_type=PadType.THT,
            layers=["*.Cu", "*.Mask"],
        ))
        pin_num += 1

    return pads


def _calculate_sip_pads(component: ComponentData) -> list[PadInfo]:
    """SIP: single inline through-hole pads."""
    dims = component.dimensions
    lead_count = dims.lead_count
    pitch = dims.lead_pitch or 2.54
    hole_diameter = dims.lead_width or 0.8
    pad_diameter = hole_diameter + 0.6

    pads: list[PadInfo] = []
    start_y = -(lead_count - 1) * pitch / 2
    for i in range(lead_count):
        pads.append(PadInfo(
            number=str(i + 1),
            x=0.0,
            y=round(start_y + i * pitch, 4),
            width=pad_diameter,
            height=pad_diameter,
            shape=PadShape.CIRCLE,
            pad_type=PadType.THT,
            layers=["*.Cu", "*.Mask"],
        ))
    return pads


def _calculate_to_pads(component: ComponentData) -> list[PadInfo]:
    """TO packages (TO-220, TO-252/DPAK, TO-263/D2PAK, TO-92, etc.)."""
    dims = component.dimensions
    lead_count = dims.lead_count or 3
    pitch = dims.lead_pitch or 2.54
    hole_diameter = dims.lead_width or 1.0
    pad_diameter = hole_diameter + 0.6

    pads: list[PadInfo] = []
    start_x = -(lead_count - 1) * pitch / 2
    for i in range(lead_count):
        pads.append(PadInfo(
            number=str(i + 1),
            x=round(start_x + i * pitch, 4),
            y=0.0,
            width=pad_diameter,
            height=pad_diameter,
            shape=PadShape.CIRCLE,
            pad_type=PadType.THT,
            layers=["*.Cu", "*.Mask"],
        ))

    # TO-220 style: add mounting tab pad if thermal pad specified
    if dims.thermal_pad_width and dims.thermal_pad_height:
        pads.append(PadInfo(
            number=str(lead_count + 1),
            x=0.0,
            y=round(-dims.body_height / 2, 4),
            width=dims.thermal_pad_width,
            height=dims.thermal_pad_height,
            shape=PadShape.RECT,
            pad_type=PadType.THT,
            layers=["*.Cu", "*.Mask"],
        ))

    return pads
