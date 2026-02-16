"""Symbol (.kicad_sym) generator."""

from __future__ import annotations

from pathlib import Path

from llmediter.core.models import ComponentData
from llmediter.generators.templates import format_symbol


def generate_symbol(
    component: ComponentData,
    output_dir: str,
    lib_name: str = "ai-datasheet-to-kicad",
) -> str:
    """Generate a .kicad_sym file. Returns the output file path."""
    content = format_symbol(
        name=component.part_number,
        pins=component.pins,
        lib_name=lib_name,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    file_path = output_path / f"{component.part_number}.kicad_sym"
    file_path.write_text(content, encoding="utf-8")

    return str(file_path)
