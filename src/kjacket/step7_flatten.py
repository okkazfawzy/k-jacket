"""Phase 4a — Flatten the jacket shell into 2D CNC cutting panels.

The K-JACKET shell is a coaxial stack of per-band rings (see ``step6_cad``).
Each band ``i`` is a cylinder of outer radius ``ro_i`` (envelope-safe max over
its two bounding slices) and height ``dz_i``. A right circular cylinder is a
developable surface: it unrolls to an exact rectangle of

    width  = perimeter = 2 * pi * ro_i
    height = dz_i

so the whole jacket produces one clean, CNC-cuttable **rectangle per band**.
Joining the panel edges around the part reconstructs the stepped shell, and no
darts are required because every band stays a true cylinder (this matches the
envelope-safe constant-radius STEP export in ``step6_cad``).

Outputs a single DXF ``jacket_flat_panels.dxf`` with all panel outlines laid
out on a grid, plus a machine-readable panel list (``perimeters`` and
rectangle bounds) for CAM nesting or material-cost estimation.

``seam_allowance_mm`` is offset outward on each panel edge so the fabric can be
hemmed / overlapped during assembly; it does not change the net shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .step6_cad import JacketSection, build_jacket_section

# extra DXF modelspace area (mm) reserved around the laid-out panels
_LAYOUT_GAP_MM = 30.0
# grid gutter between successive panels when stacking in the flat DXF
_GRID_X_GUTTER_MM = 40.0


@dataclass(slots=True)
class FlatPanel:
    """One unfolded band: an exact rectangle of height dz and width perimeter.

    ``x0, y0, width, height`` are the axis-aligned rectangle in the flat DXF.
    """

    x0: float
    y0: float
    width: float
    height: float
    z_start_mm: float
    z_end_mm: float
    outer_radius_mm: float
    perimeter_mm: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "x0": round(self.x0, 4),
            "y0": round(self.y0, 4),
            "width_mm": round(self.width, 4),
            "height_mm": round(self.height, 4),
            "perimeter_mm": round(self.perimeter_mm, 4),
            "outer_radius_mm": round(self.outer_radius_mm, 4),
            "axial_span_mm": [round(self.z_start_mm, 4), round(self.z_end_mm, 4)],
        }


def flatten_section(section: JacketSection,
                    seam_allowance_mm: float = 20.0) -> list[FlatPanel]:
    """Unwrap each axial band of the jacket into one rectangular flat panel.

    ``seam_allowance_mm`` is added to every panel edge (both dimensions) so the
    fabric can be hemmed / overlapped in assembly.
    """
    if section.n < 2:
        raise ValueError("need at least two axial slices to flatten")
    panels: list[FlatPanel] = []
    x = 0.0
    row_height = 0.0
    for i in range(section.n - 1):
        dz = section.z_mm[i + 1] - section.z_mm[i]
        if dz < 1e-9:
            continue
        ro = max(section.outer_radius_mm[i], section.outer_radius_mm[i + 1])
        width = 2.0 * math.pi * ro + 2.0 * seam_allowance_mm
        height = dz + 2.0 * seam_allowance_mm
        panels.append(
            FlatPanel(
                x0=x,
                y0=0.0,
                width=width,
                height=height,
                z_start_mm=section.z_mm[i],
                z_end_mm=section.z_mm[i + 1],
                outer_radius_mm=ro,
                perimeter_mm=2.0 * math.pi * ro,
            )
        )
        x += width + _GRID_X_GUTTER_MM
        row_height = max(row_height, height)
    return panels


def export_flat_panels_dxf(panels: list[FlatPanel], out_path: str | Path) -> Path:
    """Write every flat panel as a closed rectangle outline to DXF (R2000)."""
    try:
        import ezdxf
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise _FlattenError(
            "ezdxf not installed; flat-panel DXF requires the global Python stack"
        ) from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2000")
    msp = doc.modelspace()
    for idx, p in enumerate(panels):
        corners = [
            (p.x0, p.y0),
            (p.x0 + p.width, p.y0),
            (p.x0 + p.width, p.y0 + p.height),
            (p.x0, p.y0 + p.height),
        ]
        msp.add_lwpolyline(corners, close=True)
        msp.add_text(f"P{idx + 1}", dxfattribs={"height": 8.0}).set_placement(
            (p.x0 + p.width / 2.0, p.y0 + p.height / 2.0)
        )
    doc.saveas(str(out))
    return out


class _FlattenError(RuntimeError):
    pass


def flatten_report(section: JacketSection, panels: list[FlatPanel],
                   seam_allowance_mm: float,
                   out_path: str | Path) -> dict[str, Any]:
    total_net_area = sum(
        2.0 * math.pi * p.outer_radius_mm * (p.z_end_mm - p.z_start_mm)
        for p in panels
    )
    total_panel_area = sum(p.width * p.height for p in panels)
    return {
        "panels": len(panels),
        "dxf_file": str(out_path),
        "seam_allowance_mm": seam_allowance_mm,
        "total_jacket_surface_mm2": round(section.surface_area_mm2(), 4),
        "total_panel_net_mm2": round(total_net_area, 4),
        "total_panel_incl_seam_mm2": round(total_panel_area, 4),
        "bounding_w_mm": round(max(p.x0 + p.width for p in panels) + _LAYOUT_GAP_MM, 4),
        "bounding_h_mm": round(max(p.y0 + p.height for p in panels) + _LAYOUT_GAP_MM, 4),
        "note": "one exact rectangle per axial band; join edges to rebuild stepped shell",
    }


def flatten_job(profile: dict, config: Any, seam_allowance_mm: float = 20.0) -> dict:
    """One-shot helper: build section, flatten, and write the DXF + return report."""
    section = build_jacket_section(profile, config)
    panels = flatten_section(section, seam_allowance_mm=seam_allowance_mm)
    out = export_flat_panels_dxf(panels, "artifacts/jacket_flat_panels.dxf")
    return {"section": section, "panels": panels, "report": flatten_report(
        section, panels, seam_allowance_mm, out),
        "dxf_path": out}
