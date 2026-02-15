"""IPC-7351 land pattern rules for SMD footprint generation."""

from __future__ import annotations

from dataclasses import dataclass

from llmediter.core.models import PackageDimensions, PackageFamily


@dataclass(frozen=True)
class IpcLandPattern:
    """Calculated IPC-7351 land pattern parameters (all in mm)."""

    pad_width: float
    pad_height: float
    pad_pitch: float
    courtyard_margin: float
    silkscreen_offset: float
    solder_mask_expansion: float
    fab_line_width: float


# IPC-7351 density levels
DENSITY_MOST = "most"       # Most land (reflow)
DENSITY_NOMINAL = "nominal"  # Nominal land
DENSITY_LEAST = "least"     # Least land (wave)


def calculate_land_pattern(
    dims: PackageDimensions,
    family: PackageFamily,
    density: str = DENSITY_NOMINAL,
) -> IpcLandPattern:
    """Calculate IPC-7351 compliant land pattern from package dimensions."""
    # Density-dependent parameters
    courtyard = _courtyard_margin(density)
    mask_expansion = _solder_mask_expansion(density)
    toe, heel, side = _fillet_goals(family, density)

    lead_width = dims.lead_width or 0.25
    lead_length = dims.lead_length or 0.4

    # Pad width = lead width + 2 * side fillet
    pad_width = lead_width + 2 * side

    # Pad height = lead length + toe + heel fillet
    pad_height = lead_length + toe + heel

    pitch = dims.lead_pitch or 0.5

    return IpcLandPattern(
        pad_width=round(pad_width, 3),
        pad_height=round(pad_height, 3),
        pad_pitch=pitch,
        courtyard_margin=courtyard,
        silkscreen_offset=0.15,
        solder_mask_expansion=mask_expansion,
        fab_line_width=0.1,
    )


def _courtyard_margin(density: str) -> float:
    """IPC-7351 courtyard margin by density level."""
    margins = {
        DENSITY_MOST: 0.50,
        DENSITY_NOMINAL: 0.25,
        DENSITY_LEAST: 0.12,
    }
    return margins.get(density, 0.25)


def _solder_mask_expansion(density: str) -> float:
    """Solder mask expansion."""
    expansions = {
        DENSITY_MOST: 0.07,
        DENSITY_NOMINAL: 0.05,
        DENSITY_LEAST: 0.03,
    }
    return expansions.get(density, 0.05)


def _fillet_goals(
    family: PackageFamily, density: str
) -> tuple[float, float, float]:
    """IPC-7351 fillet goals (toe, heel, side) by package family and density.

    Returns (toe_fillet, heel_fillet, side_fillet) in mm.
    """
    # Simplified IPC-7351 fillet tables
    fillets: dict[str, dict[str, tuple[float, float, float]]] = {
        # QFN/DFN: no-lead packages
        "no_lead": {
            DENSITY_MOST: (0.55, 0.00, 0.05),
            DENSITY_NOMINAL: (0.40, 0.00, 0.00),
            DENSITY_LEAST: (0.25, 0.00, -0.04),
        },
        # SOIC/SOP/SSOP/TSSOP/MSOP: gull-wing
        "gull_wing": {
            DENSITY_MOST: (0.55, 0.45, 0.05),
            DENSITY_NOMINAL: (0.35, 0.35, 0.03),
            DENSITY_LEAST: (0.15, 0.25, 0.01),
        },
        # QFP/LQFP/TQFP: also gull-wing but fine pitch
        "fine_pitch": {
            DENSITY_MOST: (0.55, 0.45, 0.05),
            DENSITY_NOMINAL: (0.25, 0.25, 0.01),
            DENSITY_LEAST: (0.15, 0.15, -0.02),
        },
        # BGA: ball grid array
        "bga": {
            DENSITY_MOST: (0.0, 0.0, 0.0),
            DENSITY_NOMINAL: (0.0, 0.0, 0.0),
            DENSITY_LEAST: (0.0, 0.0, 0.0),
        },
        # SOT: small outline transistor
        "sot": {
            DENSITY_MOST: (0.55, 0.45, 0.05),
            DENSITY_NOMINAL: (0.35, 0.35, 0.03),
            DENSITY_LEAST: (0.15, 0.25, 0.01),
        },
    }

    category_map: dict[PackageFamily, str] = {
        PackageFamily.QFN: "no_lead",
        PackageFamily.DFN: "no_lead",
        PackageFamily.SOIC: "gull_wing",
        PackageFamily.SOP: "gull_wing",
        PackageFamily.SSOP: "gull_wing",
        PackageFamily.TSSOP: "gull_wing",
        PackageFamily.MSOP: "gull_wing",
        PackageFamily.QFP: "fine_pitch",
        PackageFamily.LQFP: "fine_pitch",
        PackageFamily.TQFP: "fine_pitch",
        PackageFamily.BGA: "bga",
        PackageFamily.WLP: "bga",
        PackageFamily.CSP: "bga",
        PackageFamily.SOT: "sot",
        PackageFamily.SOD: "sot",
        PackageFamily.DIP: "gull_wing",
        PackageFamily.SIP: "gull_wing",
        PackageFamily.TO: "sot",
        PackageFamily.PLCC: "gull_wing",
        PackageFamily.CUSTOM: "gull_wing",
    }

    category = category_map.get(family, "gull_wing")
    return fillets[category][density]
