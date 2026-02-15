"""Symbol and footprint content validation."""

from __future__ import annotations

from contextlib import suppress

from llmediter.core.models import (
    ComponentData,
    PinInfo,
    PinSide,
    PinType,
    ValidationIssue,
)


def validate_symbol(component: ComponentData) -> list[ValidationIssue]:
    """Validate symbol data for correctness."""
    issues: list[ValidationIssue] = []

    issues.extend(_check_pin_numbers(component.pins))
    issues.extend(_check_pin_names(component.pins))
    issues.extend(_check_power_pins(component.pins))
    issues.extend(_check_pin_side_conventions(component.pins))

    return issues


def _check_pin_numbers(pins: list[PinInfo]) -> list[ValidationIssue]:
    """Verify pin numbers are unique and sequential."""
    issues: list[ValidationIssue] = []
    numbers = [p.number for p in pins]

    # Check uniqueness
    seen: set[str] = set()
    for num in numbers:
        if num in seen:
            issues.append(ValidationIssue(
                level="error",
                message=f"Duplicate pin number: {num}",
                field=f"pins.{num}",
                code="pin_number_duplicate",
            ))
        seen.add(num)

    # Check if numeric pins are sequential
    numeric_pins = []
    for n in numbers:
        with suppress(ValueError):
            numeric_pins.append(int(n))

    if numeric_pins:
        numeric_pins.sort()
        expected = list(range(numeric_pins[0], numeric_pins[-1] + 1))
        missing = set(expected) - set(numeric_pins)
        if missing:
            issues.append(ValidationIssue(
                level="warning",
                message=f"Missing pin numbers: {sorted(missing)}",
                field="pins",
                code="pin_number_missing",
            ))

    return issues


def _check_pin_names(pins: list[PinInfo]) -> list[ValidationIssue]:
    """Check for suspicious pin names."""
    issues: list[ValidationIssue] = []
    for pin in pins:
        if not pin.name or pin.name.isspace():
            issues.append(ValidationIssue(
                level="warning",
                message=f"Pin {pin.number} has empty name",
                field=f"pins.{pin.number}",
                code="pin_name_empty",
            ))
    return issues


def _check_power_pins(pins: list[PinInfo]) -> list[ValidationIssue]:
    """Verify component has at least one power and one ground pin."""
    issues: list[ValidationIssue] = []

    has_power = any(
        p.pin_type == PinType.POWER_IN
        and p.name.upper() not in ("GND", "VSS", "AGND", "DGND")
        for p in pins
    )
    has_ground = any(
        p.name.upper() in ("GND", "VSS", "AGND", "DGND")
        for p in pins
    )

    if not has_power:
        issues.append(ValidationIssue(
            level="info",
            message="No power supply pin (VCC/VDD) detected",
            field="pins",
            code="no_power_pin",
        ))

    if not has_ground:
        issues.append(ValidationIssue(
            level="info",
            message="No ground pin (GND/VSS) detected",
            field="pins",
            code="no_ground_pin",
        ))

    return issues


def _check_pin_side_conventions(pins: list[PinInfo]) -> list[ValidationIssue]:
    """Verify pin side assignments follow standard schematic conventions.

    Standard conventions:
    - GND/VSS → BOTTOM
    - VCC/VDD/VIN → TOP
    - Outputs → RIGHT
    """
    issues: list[ValidationIssue] = []

    _GROUND_KEYWORDS = {"GND", "VSS", "AGND", "DGND", "PGND"}
    _POWER_PREFIXES = ("VCC", "VDD", "VIN", "VBAT", "AVDD", "DVDD", "PVDD")

    for pin in pins:
        name = pin.name.upper().replace("/", "").replace("~", "")

        # Ground pins must be on BOTTOM
        if name in _GROUND_KEYWORDS or "GND" in name or "VSS" in name:
            if pin.side != PinSide.BOTTOM:
                issues.append(ValidationIssue(
                    level="warning",
                    message=f"Pin {pin.number} ({pin.name}) is ground but placed on {pin.side.value} (should be bottom)",
                    field=f"pins.{pin.number}.side",
                    code="pin_side_convention",
                ))

        # Power supply pins should be on TOP
        elif any(name.startswith(p) for p in _POWER_PREFIXES):
            if pin.side != PinSide.TOP:
                issues.append(ValidationIssue(
                    level="warning",
                    message=f"Pin {pin.number} ({pin.name}) is power supply but placed on {pin.side.value} (should be top)",
                    field=f"pins.{pin.number}.side",
                    code="pin_side_convention",
                ))

    return issues
