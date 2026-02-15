"""DFM (Design for Manufacturing) validation rules."""

from __future__ import annotations

from llmediter.core.models import ComponentData, PadInfo, ValidationIssue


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


def _check_pad_sizes(pads: list[PadInfo]) -> list[ValidationIssue]:
    """Verify pad dimensions are within reasonable ranges."""
    issues: list[ValidationIssue] = []
    for pad in pads:
        if pad.width < MIN_PAD_SIZE or pad.height < MIN_PAD_SIZE:
            issues.append(ValidationIssue(
                level="warning",
                message=f"Pad {pad.number} is very small ({pad.width}x{pad.height} mm)",
                field=f"pads.{pad.number}",
            ))
        if pad.width > 20 or pad.height > 20:
            issues.append(ValidationIssue(
                level="warning",
                message=f"Pad {pad.number} is unusually large ({pad.width}x{pad.height} mm)",
                field=f"pads.{pad.number}",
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
                ))
            elif clearance < MIN_PAD_CLEARANCE and clearance >= 0:
                issues.append(ValidationIssue(
                    level="warning",
                    message=(
                        f"Pads {p1.number} and {p2.number} "
                        f"clearance is only {clearance:.3f} mm"
                    ),
                    field=f"pads.{p1.number}",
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
        ))

    if dims.body_width > MAX_BODY_SIZE or dims.body_height > MAX_BODY_SIZE:
        issues.append(ValidationIssue(
            level="warning",
            message=f"Body size {dims.body_width}x{dims.body_height} mm seems unusually large",
            field="dimensions",
        ))

    if dims.lead_pitch and dims.lead_pitch < 0.2:
        issues.append(ValidationIssue(
            level="warning",
            message=f"Lead pitch {dims.lead_pitch} mm is very fine",
            field="dimensions.lead_pitch",
        ))

    return issues


def _check_pad_count(component: ComponentData) -> list[ValidationIssue]:
    """Verify pad count matches pin count."""
    issues: list[ValidationIssue] = []
    pad_count = len(component.pads)
    pin_count = len(component.pins)

    if pad_count > 0 and pin_count > 0:
        # Allow +1 for thermal pad
        if abs(pad_count - pin_count) > 1:
            issues.append(ValidationIssue(
                level="warning",
                message=f"Pad count ({pad_count}) differs from pin count ({pin_count})",
                field="pads",
            ))

    return issues
