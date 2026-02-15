"""DFM (Design for Manufacturing) validation rules."""

from __future__ import annotations

from statistics import median

from llmediter.generators.ipc_rules import calculate_land_pattern
from llmediter.core.models import ComponentData, PackageFamily, PadInfo, ValidationIssue


# Minimum clearance between adjacent pads (mm)
MIN_PAD_CLEARANCE = 0.1

# Minimum pad size (mm)
MIN_PAD_SIZE = 0.15

# Maximum reasonable body size (mm)
MAX_BODY_SIZE = 100.0


def validate_footprint(component: ComponentData) -> list[ValidationIssue]:
    """Run DFM validation checks on a component's footprint data."""
    issues: list[ValidationIssue] = []

    issues.extend(_check_pad_sizes(component.pads))
    issues.extend(_check_pad_clearances(component.pads))
    issues.extend(_check_body_dimensions(component))
    issues.extend(_check_pad_count(component))

    return issues


def evaluate_footprint_geometry(component: ComponentData) -> tuple[list[ValidationIssue], float]:
    """Run geometry-focused checks and return (issues, quality_score_0_to_100)."""
    issues = validate_footprint(component)
    issues.extend(_check_pad_shape_rules(component))
    issues.extend(_check_pitch_consistency(component.pads))
    issues.extend(_check_courtyard_margin(component))
    issues.extend(_check_silkscreen_clearance(component))
    return issues, _score_issues(issues)


def issues_to_router_context(
    issues: list[ValidationIssue], target: str
) -> list[dict[str, str]]:
    """Convert validation issues into machine-readable router context."""
    out: list[dict[str, str]] = []
    for issue in issues:
        out.append({
            "target": target,
            "severity": issue.level,
            "code": issue.code or "unspecified",
            "description": issue.message,
            "field": issue.field,
        })
    return out


def _check_pad_sizes(pads: list[PadInfo]) -> list[ValidationIssue]:
    """Verify pad dimensions are within reasonable ranges."""
    issues: list[ValidationIssue] = []
    for pad in pads:
        if pad.width < MIN_PAD_SIZE or pad.height < MIN_PAD_SIZE:
            issues.append(ValidationIssue(
                level="warning",
                message=f"Pad {pad.number} is very small ({pad.width}x{pad.height} mm)",
                field=f"pads.{pad.number}",
                code="pad_too_small",
            ))
        if pad.width > 20 or pad.height > 20:
            issues.append(ValidationIssue(
                level="warning",
                message=f"Pad {pad.number} is unusually large ({pad.width}x{pad.height} mm)",
                field=f"pads.{pad.number}",
                code="pad_too_large",
            ))
    return issues


def _check_pad_clearances(pads: list[PadInfo]) -> list[ValidationIssue]:
    """Check minimum clearance between adjacent pads."""
    issues: list[ValidationIssue] = []
    for i, p1 in enumerate(pads):
        for p2 in pads[i + 1 :]:
            dx = abs(p1.x - p2.x) - (p1.width + p2.width) / 2
            dy = abs(p1.y - p2.y) - (p1.height + p2.height) / 2
            clearance = max(dx, dy)

            if dx < 0 and dy < 0:
                issues.append(ValidationIssue(
                    level="error",
                    message=f"Pads {p1.number} and {p2.number} overlap",
                    field=f"pads.{p1.number}",
                    code="pad_overlap",
                ))
            elif clearance < MIN_PAD_CLEARANCE and clearance >= 0:
                issues.append(ValidationIssue(
                    level="warning",
                    message=(
                        f"Pads {p1.number} and {p2.number} "
                        f"clearance is only {clearance:.3f} mm"
                    ),
                    field=f"pads.{p1.number}",
                    code="pad_clearance_low",
                ))
    return issues


def _check_body_dimensions(component: ComponentData) -> list[ValidationIssue]:
    """Validate body dimensions are reasonable."""
    issues: list[ValidationIssue] = []
    dims = component.dimensions

    if dims.body_width <= 0 or dims.body_height <= 0:
        issues.append(ValidationIssue(
            level="error",
            message="Body dimensions must be positive",
            field="dimensions.body_width",
            code="body_non_positive",
        ))

    if dims.body_width > MAX_BODY_SIZE or dims.body_height > MAX_BODY_SIZE:
        issues.append(ValidationIssue(
            level="warning",
            message=f"Body size {dims.body_width}x{dims.body_height} mm seems unusually large",
            field="dimensions",
            code="body_unusually_large",
        ))

    if dims.lead_pitch and dims.lead_pitch < 0.2:
        issues.append(ValidationIssue(
            level="warning",
            message=f"Lead pitch {dims.lead_pitch} mm is very fine",
            field="dimensions.lead_pitch",
            code="pitch_very_fine",
        ))

    return issues


def _check_pad_count(component: ComponentData) -> list[ValidationIssue]:
    """Verify pad count matches pin count."""
    issues: list[ValidationIssue] = []
    pad_count = len(component.pads)
    pin_count = len(component.pins)

    if pad_count > 0 and pin_count > 0 and abs(pad_count - pin_count) > 1:
        # Allow +1 for thermal pad (EP). Larger mismatch is a hard geometry error.
        issues.append(ValidationIssue(
            level="error",
            message=f"Pad count ({pad_count}) differs from pin count ({pin_count})",
            field="pads",
            code="pad_count_mismatch",
        ))

    return issues


def _check_pad_shape_rules(component: ComponentData) -> list[ValidationIssue]:
    """Check package-family-dependent pad shape expectations."""
    issues: list[ValidationIssue] = []
    if not component.pads:
        return issues

    family = component.package_family
    circle_count = sum(1 for p in component.pads if p.shape.value == "circle")
    total = len(component.pads)

    if family in (PackageFamily.BGA, PackageFamily.WLP, PackageFamily.CSP):
        non_circle = [p for p in component.pads if p.shape.value != "circle"]
        if non_circle:
            issues.append(ValidationIssue(
                level="error",
                message=f"{len(non_circle)} pad(s) are not circular for {family}",
                field="pads",
                code="shape_not_circular_for_bga",
            ))
    elif total > 0 and circle_count / total > 0.5:
        issues.append(ValidationIssue(
            level="warning",
            message="Most pads are circular for a non-grid-array package",
            field="pads",
            code="shape_unexpected_for_family",
        ))

    return issues


def _check_pitch_consistency(pads: list[PadInfo]) -> list[ValidationIssue]:
    """Check whether pad center spacing is internally consistent on rows/columns."""
    issues: list[ValidationIssue] = []
    if len(pads) < 4:
        return issues

    by_y: dict[float, list[PadInfo]] = {}
    by_x: dict[float, list[PadInfo]] = {}
    for pad in pads:
        by_y.setdefault(round(pad.y, 3), []).append(pad)
        by_x.setdefault(round(pad.x, 3), []).append(pad)

    issues.extend(_check_axis_pitch(by_y, axis="x"))
    issues.extend(_check_axis_pitch(by_x, axis="y"))
    return issues


def _check_axis_pitch(groups: dict[float, list[PadInfo]], axis: str) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for group_key, group_pads in groups.items():
        if len(group_pads) < 3:
            continue
        coords = sorted((p.x if axis == "x" else p.y) for p in group_pads)
        deltas = [round(coords[i + 1] - coords[i], 4) for i in range(len(coords) - 1)]
        if not deltas:
            continue
        expected = float(median(deltas))
        tolerance = max(0.03, expected * 0.12)
        inconsistent = [d for d in deltas if abs(d - expected) > tolerance]
        if inconsistent:
            issues.append(ValidationIssue(
                level="warning",
                message=(
                    f"Inconsistent pad pitch on {axis}-axis group {group_key}: "
                    f"expected ~{expected:.3f} mm"
                ),
                field="pads",
                code="pitch_inconsistent",
            ))
    return issues


def _check_courtyard_margin(component: ComponentData) -> list[ValidationIssue]:
    """Check courtyard margin against current pads (IPC nominal/fine-pitch floor)."""
    issues: list[ValidationIssue] = []
    if not component.pads:
        return issues

    dims = component.dimensions
    land = calculate_land_pattern(dims, component.package_family)
    cx = dims.body_width / 2 + land.courtyard_margin
    cy = dims.body_height / 2 + land.courtyard_margin

    max_x = max(abs(p.x) + p.width / 2 for p in component.pads)
    max_y = max(abs(p.y) + p.height / 2 for p in component.pads)
    margin_x = cx - max_x
    margin_y = cy - max_y
    effective = min(margin_x, margin_y)

    pitch = dims.lead_pitch or 0.5
    required = 0.15 if pitch < 0.5 else 0.25
    if effective < 0:
        issues.append(ValidationIssue(
            level="error",
            message=(
                f"Courtyard overlaps pads (effective margin {effective:.3f} mm)"
            ),
            field="courtyard",
            code="courtyard_overlap",
        ))
    elif effective < required:
        issues.append(ValidationIssue(
            level="error",
            message=(
                f"Courtyard margin too small ({effective:.3f} mm < {required:.3f} mm)"
            ),
            field="courtyard",
            code="courtyard_margin_too_small",
        ))
    return issues


def _check_silkscreen_clearance(component: ComponentData) -> list[ValidationIssue]:
    """Approximate silkscreen-to-pad clearance check for rectangular body outlines."""
    issues: list[ValidationIssue] = []
    if not component.pads:
        return issues

    sx = component.dimensions.body_width / 2 + 0.15
    sy = component.dimensions.body_height / 2 + 0.15
    required = 0.1
    hit_count = 0

    for pad in component.pads:
        x0 = pad.x - pad.width / 2
        x1 = pad.x + pad.width / 2
        y0 = pad.y - pad.height / 2
        y1 = pad.y + pad.height / 2

        # Vertical silk lines (x = +/- sx), active when y-ranges overlap.
        if y1 >= -sy and y0 <= sy:
            left_clear = abs((-sx) - pad.x) - pad.width / 2
            right_clear = abs(sx - pad.x) - pad.width / 2
            if left_clear < required or right_clear < required:
                hit_count += 1

        # Horizontal silk lines (y = +/- sy), active when x-ranges overlap.
        if x1 >= -sx and x0 <= sx:
            top_clear = abs((-sy) - pad.y) - pad.height / 2
            bottom_clear = abs(sy - pad.y) - pad.height / 2
            if top_clear < required or bottom_clear < required:
                hit_count += 1

    if hit_count > 0:
        issues.append(ValidationIssue(
            level="error",
            message=(
                f"Silkscreen clearance to pads is below {required:.2f} mm "
                f"for {hit_count} intersection(s)"
            ),
            field="silkscreen",
            code="silkscreen_pad_clearance",
        ))
    return issues


def _score_issues(issues: list[ValidationIssue]) -> float:
    """Map validation issue list to a simple 0..100 quality score."""
    score = 100.0
    for issue in issues:
        level = issue.level.lower()
        if level == "error":
            score -= 28
        elif level == "warning":
            score -= 12
        else:
            score -= 3
    return max(0.0, score)
