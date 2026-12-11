"""Phase 2 — Parametric jacket CAD generation from the canonical profile.

Strategy:
The Phase 1 canonical profile is a list of axial slices ``(z_mm, OD_mm)`` of
the part. A K-JACKET insulation jacket is a thin coaxial shell that hugs that
outer surface: a solid of revolution of a radial band

    z in [z0 .. zN],  r in [OD/2 + clearance .. OD/2 + clearance + thickness]

Cross-section is an axis-monotone annular band, so a single closed polygon
rotated 360deg around the axial axis produces the full jacket as a clean B-rep.

Outputs: STEP (AP214, CadQuery) for SolidWorks, DXF (ezdxf) with the ring
contours for CNC cutting, and a derived ``jacket.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config2 import Phase2Config


class CadExportError(Exception):
    """Raised when the exporter dependency is unavailable in this env."""


@dataclass(slots=True)
class JacketSection:
    z_mm: list[float]
    inner_radius_mm: list[float]
    outer_radius_mm: list[float]

    @property
    def n(self) -> int:
        return len(self.z_mm)

    def ring_points(self) -> list[tuple[float, float]]:
        """Closed band outline as ``(radius, z)``, CW along the inner edge then
        CCW back along the outer edge — a simple monotone polygon ring."""
        outs = list(zip(self.outer_radius_mm, self.z_mm))
        pts = [(float(r), float(z)) for r, z in zip(self.inner_radius_mm, self.z_mm)]
        pts += [(float(r), float(z)) for r, z in reversed(outs)]
        return pts

    def volume_mm3(self) -> float:
        """Revolved shell volume ∫π(r_o² - r_i²) dz via trapezoid rule."""
        z = np.asarray(self.z_mm)
        ro = np.asarray(self.outer_radius_mm)
        ri = np.asarray(self.inner_radius_mm)
        return float(np.trapz(np.pi * (ro**2 - ri**2), z))

    def surface_area_mm2(self) -> float:
        z = np.asarray(self.z_mm)
        ro = np.asarray(self.outer_radius_mm)
        return float(np.trapz(2.0 * np.pi * ro * np.sqrt(1.0 + 0.0 * z), z))

    def as_dict(self) -> dict[str, Any]:
        return {
            "z_mm": [round(float(v), 4) for v in self.z_mm],
            "inner_radius_mm": [round(float(v), 4) for v in self.inner_radius_mm],
            "outer_radius_mm": [round(float(v), 4) for v in self.outer_radius_mm],
            "outer_diameter_mm": [round(float(2 * v), 4) for v in self.outer_radius_mm],
            "volume_mm3": round(self.volume_mm3(), 4),
            "n_slices": len(self.z_mm),
        }


def build_jacket_section(profile: dict, config: Phase2Config | None = None) -> JacketSection:
    """Map a canonical profile dict onto a jacket shell section."""
    config = config or Phase2Config()
    z = np.asarray([float(v) for v in profile["z_mm"]], dtype=float)
    od = np.asarray([float(v) for v in profile["diameter_mm"]], dtype=float)
    if len(z) != len(od) or len(z) < 2:
        raise ValueError("profile must contain matching z_mm / diameter_mm arrays (>=2)")

    if config.axial_cover_mm > 0:
        pad = abs(config.axial_cover_mm) / 2.0
        z = np.concatenate([[z[0] - pad], z, [z[-1] + pad]])
        od = np.concatenate([[od[0]], od, [od[-1]]])

    rin = od / 2.0 + config.clearance_mm
    rout = rin + config.thickness_mm
    section = JacketSection(
        z_mm=[float(v) for v in z],
        inner_radius_mm=[float(v) for v in rin],
        outer_radius_mm=[float(v) for v in rout],
    )
    if config.decimate_mm > 0:
        section = decimate_section(section, config.decimate_mm)
    return section


def decimate_section(section: JacketSection, tolerance_mm: float) -> JacketSection:
    """Merge axial slices whose radii stay within ``tolerance_mm`` of the group max.

    Envelope-safe: each merged group is emitted as a constant-radius STEP at the
    group's maximum radius (never interpolated), so the jacket surface can never
    dip below any measured point in its span — the guarantee required for
    zero-gap fit. Consecutive constant/gentle profiles collapse to a few
    cylinders (fast fuse), while real steps (hubs, raised faces) are kept.
    """
    z = list(section.z_mm)
    ri = list(section.inner_radius_mm)
    ro = list(section.outer_radius_mm)
    if len(z) < 3:
        return section

    out: list[tuple[float, float, float]] = []  # (inner, outer, z)
    n = len(z)
    grp_start = 0
    grp_ro, grp_ri = ro[0], ri[0]

    def emit(zlo_index: int, zhi_index: int, max_ro: float, max_ri: float) -> None:
        if zhi_index > zlo_index:
            out.append((max_ri, max_ro, z[zlo_index]))
        out.append((max_ri, max_ro, z[zhi_index]))

    for i in range(1, n):
        if abs(ro[i] - grp_ro) > tolerance_mm or abs(ri[i] - grp_ri) > tolerance_mm:
            emit(grp_start, i - 1, grp_ro, grp_ri)
            grp_start = i
            grp_ro, grp_ri = ro[i], ri[i]
        else:
            grp_ro, grp_ri = max(grp_ro, ro[i]), max(grp_ri, ri[i])
    emit(grp_start, n - 1, grp_ro, grp_ri)

    # collapse duplicate z (degenerate zero-height segments)
    pts = [(r_i, r_o, zz) for r_i, r_o, zz in out]
    cleaned: list[tuple[float, float, float]] = []
    for p in pts:
        if not cleaned or abs(cleaned[-1][2] - p[2]) > 1e-9:
            cleaned.append(p)
        else:
            cleaned[-1] = (max(cleaned[-1][0], p[0]), max(cleaned[-1][1], p[1]), p[2])

    return JacketSection(
        z_mm=[p[2] for p in cleaned],
        inner_radius_mm=[p[0] for p in cleaned],
        outer_radius_mm=[p[1] for p in cleaned],
    )


def _jacket_rings(section: JacketSection, cq) -> list:
    """Per-segment ring solids, exactly abutting along shared planar caps.

    Each ring is a single pair of coaxial cylinders cut once (outer minus
    inner), with radius = max of the two bounding slices so the segment is
    envelope-safe. Rings are returned SEPARATE (a STEP compound, union-free):
    cross-segment Boolean unions are unreliable in the Py3.13 OCC build
    (`StdFail_NotDone` everywhere), but a simple cylinder-minus-cylinder cut is
    exact and fast. Downstream CAD combine them trivially if a single body is
    wanted; the DXF cutting profile stays the exact cone-based contour.
    """
    parts: list = []
    z = section.z_mm
    for i in range(section.n - 1):
        ro = max(section.outer_radius_mm[i], section.outer_radius_mm[i + 1])
        ri = max(section.inner_radius_mm[i], section.inner_radius_mm[i + 1])
        h = z[i + 1] - z[i]
        if h < 1e-9 or ro <= ri:
            continue
        mid = (z[i] + z[i + 1]) / 2.0
        outer = cq.Solid.makeCylinder(ro, h, (0.0, mid, 0.0), (1.0, 0.0, 0.0))
        inner = cq.Solid.makeCylinder(ri, h, (0.0, mid, 0.0), (1.0, 0.0, 0.0))
        parts.append(outer.cut(inner))
    return parts


def export_step(section: JacketSection, out_path: str | Path,
                product_name: str | None = None) -> Path:
    """Composite the jacket from axial ring segments and export STEP AP214.

    Note: CadQuery 2.8's `revolve`/`BRepPrimAPI_MakeRevol` raises
    ``StdFail_NotDone`` on Python 3.13 (OCP bug, docs-example reproduces it),
    and cross-segment Boolean UNIONS are similarly unreliable on that build.
    So the shell is exported as a compound of per-segment rings — each ring a
    single, exact coaxial cylinder-minus-cylinder cut — with no cross-segment
    Boolean operations at all (fast and robust).

    When ``product_name`` is given the STEP carries it as the product identity
    (B2.2 material/thickness/thermal merge); otherwise the default is used.
    """
    try:
        import cadquery as cq
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise CadExportError(
            "CadQuery is not installed in this Python environment; "
            "run CAD export under Python 3.13 (`python`, global stack)"
        ) from exc

    rings = _jacket_rings(section, cq)
    if not rings:
        raise CadExportError("no jacket segments to export (empty section)")
    body = rings[0] if len(rings) == 1 else cq.Compound.makeCompound(rings)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if product_name:
        from .step6d_bom import write_step

        return write_step(body, out, product_name)
    cq.exporters.export(body, str(out), exportType="STEP", unit="MM")
    return out


def export_dxf(section: JacketSection, out_path: str | Path) -> Path:
    """Write the ring + inner/outer contours to DXF (R2000) for CNC cutting."""
    try:
        import ezdxf
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise CadExportError(
            "ezdxf not installed; DXF export requires the global Python stack"
        ) from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2000")
    msp = doc.modelspace()
    msp.add_lwpolyline([(float(r), float(z)) for r, z in section.ring_points()], close=True)
    msp.add_lwpolyline([(float(r), float(z)) for r, z in zip(section.inner_radius_mm, section.z_mm)])
    msp.add_lwpolyline([(float(r), float(z)) for r, z in zip(section.outer_radius_mm, section.z_mm)])
    doc.saveas(str(out))
    return out


def jacket_report(section: JacketSection, classification: dict, profile: dict,
                  config: Phase2Config) -> dict[str, Any]:
    """Human/QA-facing summary of the generated jacket."""
    inner_min = float(min(section.inner_radius_mm))
    inner_max = float(max(section.inner_radius_mm))
    return {
        "family": classification.get("part_family"),
        "clearance_mm": config.clearance_mm,
        "thickness_mm": config.thickness_mm,
        "decimate_tol_mm": config.decimate_mm,
        "cad_slices": section.n,
        "cad_solids": max(section.n - 1, 0),
        "axial_range_mm": [round(min(section.z_mm), 4), round(max(section.z_mm), 4)],
        "relative_tolerance_mm": max(config.thickness_mm, config.clearance_mm) / 2.0,
        "jacket_inner_radius_min_mm": round(inner_min, 4),
        "jacket_inner_radius_max_mm": round(inner_max, 4),
        "jacket_outer_diameter_max_mm": round(2.0 * inner_max + 2.0 * config.thickness_mm, 4),
        "volume_mm3": round(section.volume_mm3(), 4),
        "surface_area_mm2": round(section.surface_area_mm2(), 4),
    }