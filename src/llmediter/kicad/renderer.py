"""KiCad CLI SVG renderer for symbol and footprint preview."""

import re
import subprocess
import tempfile
from pathlib import Path

from llmediter.core.exceptions import KicadRenderError


class KicadRenderer:
    """Renders .kicad_sym and .kicad_mod files to SVG using kicad-cli."""

    def __init__(self, kicad_cli_path: str = "kicad-cli") -> None:
        self._cli = kicad_cli_path
        self._available: bool | None = None

    def is_available(self) -> bool:
        """Check if kicad-cli is accessible."""
        if self._available is not None:
            return self._available
        try:
            result = subprocess.run(
                [self._cli, "version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self._available = result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._available = False
        return self._available

    def render_symbol_svg(self, kicad_sym_path: str, symbol_name: str) -> str:
        """Export a symbol to SVG. Returns SVG content as string."""
        sym_path = Path(kicad_sym_path)
        if not sym_path.exists():
            raise KicadRenderError(f"Symbol file not found: {kicad_sym_path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                subprocess.run(
                    [
                        self._cli, "sym", "export", "svg",
                        "--symbol", symbol_name,
                        "-o", tmpdir,
                        str(sym_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
            except subprocess.CalledProcessError as e:
                raise KicadRenderError(
                    f"kicad-cli symbol export failed: {e.stderr}"
                ) from e
            except subprocess.TimeoutExpired as e:
                raise KicadRenderError("kicad-cli symbol export timed out") from e

            svg = _read_first_svg(tmpdir)
            return _fit_svg_to_symbol(svg)

    def render_footprint_svg(self, kicad_mod_path: str) -> str:
        """Export a footprint to SVG. Returns SVG content as string."""
        mod_path = Path(kicad_mod_path)
        if not mod_path.exists():
            raise KicadRenderError(f"Footprint file not found: {kicad_mod_path}")

        # kicad-cli fp export svg expects a .pretty directory or a single .kicad_mod
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a temporary .pretty dir with the footprint
            pretty_dir = Path(tmpdir) / "temp.pretty"
            pretty_dir.mkdir()
            target = pretty_dir / mod_path.name
            target.write_text(mod_path.read_text(encoding="utf-8"), encoding="utf-8")

            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()

            try:
                subprocess.run(
                    [
                        self._cli, "fp", "export", "svg",
                        "-o", str(output_dir),
                        str(pretty_dir),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
            except subprocess.CalledProcessError as e:
                raise KicadRenderError(
                    f"kicad-cli footprint export failed: {e.stderr}"
                ) from e
            except subprocess.TimeoutExpired as e:
                raise KicadRenderError("kicad-cli footprint export timed out") from e

            return _read_first_svg(str(output_dir))


def _read_first_svg(directory: str) -> str:
    """Find and read the first SVG file in a directory."""
    svg_files = list(Path(directory).glob("*.svg"))
    if not svg_files:
        raise KicadRenderError(f"No SVG files generated in {directory}")
    return svg_files[0].read_text(encoding="utf-8")


def _fit_svg_to_symbol(svg: str) -> str:
    """Crop SVG viewBox to focus on the symbol body and pins.

    kicad-cli renders property text (Reference, Value) at KiCad coordinates
    which don't match the SVG coordinate system used for shapes. This causes
    the viewBox to be unnecessarily large. We re-fit the viewBox around the
    rect element plus a generous margin for pin stubs and labels.
    """
    rect_match = re.search(
        r'<rect x="([\d.e+-]+)" y="([\d.e+-]+)" '
        r'width="([\d.e+-]+)" height="([\d.e+-]+)"',
        svg,
    )
    if not rect_match:
        return svg

    rx = float(rect_match.group(1))
    ry = float(rect_match.group(2))
    rw = float(rect_match.group(3))
    rh = float(rect_match.group(4))

    # Margin: pin stub (2.54mm) + pin number text (~3mm) + padding
    margin = 6.0
    new_x = rx - margin
    new_y = ry - margin
    new_w = rw + 2 * margin
    new_h = rh + 2 * margin

    new_vb = f'viewBox="{new_x:.4f} {new_y:.4f} {new_w:.4f} {new_h:.4f}"'
    svg = re.sub(r'viewBox="[^"]*"', new_vb, svg)
    svg = re.sub(r'width="[\d.]+mm"', f'width="{new_w:.4f}mm"', svg)
    svg = re.sub(r'height="[\d.]+mm"', f'height="{new_h:.4f}mm"', svg)
    return svg


def _expand_svg_viewbox(svg: str) -> str:
    """Expand SVG viewBox to include all content.

    kicad-cli sometimes generates a viewBox starting at (0,0) that clips
    text elements centered at x=0 (e.g. Reference/Value labels). This
    scans all path/text coordinates and expands the viewBox to fit.
    """
    # Find current viewBox
    vb_match = re.search(
        r'viewBox="([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)"', svg
    )
    if not vb_match:
        return svg

    vb_x = float(vb_match.group(1))
    vb_y = float(vb_match.group(2))
    vb_w = float(vb_match.group(3))
    vb_h = float(vb_match.group(4))

    # Scan all path coordinates to find actual bounds
    min_x = vb_x
    min_y = vb_y
    max_x = vb_x + vb_w
    max_y = vb_y + vb_h

    # Find coordinates in path d= attributes: M x y, L x y, etc.
    # This covers all visible content including text rendered as paths.
    # Note: kicad-cli SVG <text> elements have opacity="0" and use KiCad
    # coordinates (not SVG coordinates), so we must NOT scan them.
    for m in re.finditer(r'[ML]\s*([\d.e+-]+)\s+([\d.e+-]+)', svg):
        x, y = float(m.group(1)), float(m.group(2))
        min_x = min(min_x, x)
        min_y = min(min_y, y)
        max_x = max(max_x, x)
        max_y = max(max_y, y)

    # Add margin
    margin = 0.5
    new_x = min_x - margin
    new_y = min_y - margin
    new_w = (max_x - min_x) + 2 * margin
    new_h = (max_y - min_y) + 2 * margin

    # Only expand, never shrink
    if new_w <= vb_w and new_h <= vb_h and new_x >= vb_x and new_y >= vb_y:
        return svg

    # Replace viewBox and width/height attributes
    new_vb = f'viewBox="{new_x:.4f} {new_y:.4f} {new_w:.4f} {new_h:.4f}"'
    svg = re.sub(r'viewBox="[^"]*"', new_vb, svg)
    svg = re.sub(r'width="[\d.]+mm"', f'width="{new_w:.4f}mm"', svg)
    svg = re.sub(r'height="[\d.]+mm"', f'height="{new_h:.4f}mm"', svg)

    return svg
