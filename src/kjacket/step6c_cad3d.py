"""T — True 3D curved-jacket solids (unit-by-unit 3D modeling).

``step6_cad`` generates the straight (unrolled) jacket as a coaxial stack of
cylinder rings — correct for CNC flat cutting, but the STEP body for a **bend**
is NOT the actual curved elbow: it is a straight tube whose length equals the
bend's arc length.

This module builds the REAL 3D solid for the part in a canonical frame:

  * ``elbow``     -> torus-sector shell (annulus cross-section swept along the
                     centerline arc of radius Rc within the bending plane).
  * ``reducer``   -> constant-thickness conical shell (two coaxial ``MakeCone``
                     frusta, one boolean cut), unit #2 of the family stack.
  * (future) tee -> branched cylinders etc.

Construction is primitive-safe on the Py3.13 / CadQuery 2.8 OCC build (no
``BRepPrimAPI_MakeRevol`` on a planar face — broken there, and no cross-segment
unions): a full annulus torus is formed by ``MakeTorus(Rc,ro)`` **minus**
``MakeTorus(Rc,ri)`` (exact, one boolean), then trimmed to the arc sector with
two planar half-space ``Common`` cuts (exact, verified volumes).

The torus is developable: sector volume == the unrolled straight jacket volume,
so existing volume/panel reports stay consistent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config2 import Phase2Config


class Cad3DError(RuntimeError):
    """Raised when the CAD dependency is unavailable or the solid build fails."""


@dataclass(slots=True)
class ElbowJacketParams:
    bend_radius_mm: float      # centerline bend radius Rc (major radius)
    tube_radius_mm: float      # measured tube radius (OD/2)
    arc_span_deg: float        # bend swept angle
    clearance_mm: float        # jacket gap over tube OD
    thickness_mm: float        # jacket shell wall thickness

    @classmethod
    def from_classification(cls, detail: dict, config: Phase2Config) -> "ElbowJacketParams":
        try:
            return cls(
                bend_radius_mm=float(detail["bend_radius_mm"]),
                tube_radius_mm=float(detail["tube_radius_mm"]),
                arc_span_deg=float(detail["arc_span_deg"]),
                clearance_mm=float(config.clearance_mm),
                thickness_mm=float(config.thickness_mm),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise Cad3DError(
                f"elbow parameters incomplete for 3D jacket: {exc}"
            ) from exc

    @property
    def inner_radius_mm(self) -> float:
        return self.tube_radius_mm + self.clearance_mm

    @property
    def outer_radius_mm(self) -> float:
        return self.inner_radius_mm + self.thickness_mm

    def expected_volume_mm3(self) -> float:
        """Sector volume = span_rad * Rc * annulus_area (developable torus)."""
        span_rad = math.radians(self.arc_span_deg)
        area = math.pi * (self.outer_radius_mm**2 - self.inner_radius_mm**2)
        return span_rad * self.bend_radius_mm * area


def _torus_sector_shape(Rc: float, ro: float, ri: float, span_deg: float, cq) -> Any:
    """Solid annular torus sector in the XY bending plane, theta in [0, span].

    Robust primitives only: full annulus torus via two ``MakeTorus`` minus one
    boolean, then two planar half-space ``Common`` cuts into the exact arc
    sector. The half-spaces are chosen so their 180-degree windows overlap in
    the sector [0, span]:

        half-space A (normal +Y): theta in [0, 180]
        half-space B = A rotated by (span - 180) deg: theta in [span-180, span]
        -> intersection theta in [0, span] (works for span <= 180).
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Common
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Dir, gp_Ax1, gp_Trsf

    outer = BRepPrimAPI_MakeTorus(Rc, ro).Shape()
    inner = BRepPrimAPI_MakeTorus(Rc, ri).Shape()
    shell = BRepAlgoAPI_Cut(outer, inner).Shape()

    pad = Rc + 2.0 * ro
    box = BRepPrimAPI_MakeBox(
        gp_Pnt(-pad, 0.0, -ro * 2.0),
        gp_Pnt(pad, pad, ro * 2.0),
    ).Shape()                                             # half-space y >= 0, theta in [0, 180]
    sector = BRepAlgoAPI_Common(shell, box).Shape()
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)),
                     math.radians(span_deg - 180.0))
    box2 = BRepBuilderAPI_Transform(box, trsf).Shape()   # theta in [span-180, span]
    sector = BRepAlgoAPI_Common(sector, box2).Shape()     # theta in [0, span]
    return sector


def build_elbow_jacket(p: ElbowJacketParams) -> Any:
    """Return the CadQuery Shape of the curved elbow jacket."""
    try:
        import cadquery as cq  # noqa: F401 - ensure this env has the CAD stack
    except ImportError as exc:
        raise Cad3DError(
            "CadQuery not installed for 3D CAD; run under the global Python 3.13 stack"
        ) from exc
    raw = _torus_sector_shape(p.bend_radius_mm, p.outer_radius_mm,
                              p.inner_radius_mm, p.arc_span_deg, cq)
    return cq.Shape.cast(raw)


def export_elbow_jacket(p: ElbowJacketParams, out_path: str | Path,
                        product_name: str | None = None) -> dict[str, Any]:
    """Build the torus-sector jacket and export STEP AP214 (mm)."""
    try:
        import cadquery as cq
    except ImportError as exc:
        raise Cad3DError("CadQuery not installed") from exc

    raw = _torus_sector_shape(p.bend_radius_mm, p.outer_radius_mm,
                              p.inner_radius_mm, p.arc_span_deg, cq)
    shape = cq.Shape.cast(raw)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if product_name:
        from .step6d_bom import write_step

        write_step(shape, out, product_name)
    else:
        cq.exporters.export(shape, str(out), exportType="STEP", unit="MM")

    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props)
    volume = float(props.Mass())
    return {
        "family": "elbow",
        "solid": "torus_sector",
        "bend_radius_mm": round(p.bend_radius_mm, 4),
        "tube_radius_mm": round(p.tube_radius_mm, 4),
        "arc_span_deg": round(p.arc_span_deg, 4),
        "jacket_inner_radius_mm": round(p.inner_radius_mm, 4),
        "jacket_outer_radius_mm": round(p.outer_radius_mm, 4),
        "volume_mm3": round(volume, 4),
        "expected_volume_mm3": round(p.expected_volume_mm3(), 4),
        "volume_deviation_frac": round((volume / max(p.expected_volume_mm3(), 1e-9) - 1.0), 6),
        "step_file": str(out),
        "step_bytes": out.stat().st_size,
    }


def elbow_3d_available(detail: dict) -> bool:
    return bool(detail
                and detail.get("bend_radius_mm")
                and detail.get("tube_radius_mm")
                and detail.get("arc_span_deg"))


@dataclass(slots=True)
class ReducerJacketParams:
    """Parameters for a reducer's conical jacket shell (unit #2)."""

    od_inlet_mm: float        # large end tube OD
    od_outlet_mm: float       # small end tube OD
    length_mm: float          # axial extent of the reducer
    clearance_mm: float       # jacket gap over tube OD
    thickness_mm: float       # jacket shell wall thickness

    @classmethod
    def from_classification(cls, detail: dict, config: Phase2Config) -> "ReducerJacketParams":
        try:
            return cls(
                od_inlet_mm=float(detail["od_inlet_mm"]),
                od_outlet_mm=float(detail["od_outlet_mm"]),
                length_mm=float(detail.get("reducer_length_mm") or detail["length_mm"]),
                clearance_mm=float(config.clearance_mm),
                thickness_mm=float(config.thickness_mm),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise Cad3DError(
                f"reducer parameters incomplete for 3D jacket: {exc}"
            ) from exc

    @property
    def inner_radius_inlet_mm(self) -> float:
        return self.od_inlet_mm / 2.0 + self.clearance_mm

    @property
    def inner_radius_outlet_mm(self) -> float:
        return self.od_outlet_mm / 2.0 + self.clearance_mm

    @property
    def outer_radius_inlet_mm(self) -> float:
        return self.inner_radius_inlet_mm + self.thickness_mm

    @property
    def outer_radius_outlet_mm(self) -> float:
        return self.inner_radius_outlet_mm + self.thickness_mm

    def expected_volume_mm3(self) -> float:
        """Frustum-shell volume = outer frustum - inner frustum (exact)."""
        def frustum(r1: float, r2: float) -> float:
            return (math.pi * self.length_mm / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2)
        return frustum(self.outer_radius_inlet_mm, self.outer_radius_outlet_mm) - \
            frustum(self.inner_radius_inlet_mm, self.inner_radius_outlet_mm)


def _cone_shell_shape(ro1: float, ro2: float, ri1: float, ri2: float,
                      length: float) -> Any:
    """Annular conical-shell solid along Z, centered at the origin.

    Robust primitives on the Py3.13 OCC build: two coaxial ``MakeCone`` frusta
    (both with the larger radius at the base), one boolean ``Cut`` leaves the
    constant-thickness conical shell — the same single-boolean pattern that is
    exact for the torus. ``ri2 - ri1 == ro2 - ro1`` holds because the clearance
    and thickness are constants, so both cones share the same semi-angle.
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Vec, gp_Trsf

    outer = BRepPrimAPI_MakeCone(ro1, ro2, length).Shape()
    inner = BRepPrimAPI_MakeCone(ri1, ri2, length).Shape()
    shell = BRepAlgoAPI_Cut(outer, inner).Shape()

    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(0.0, 0.0, -length / 2.0))
    shell = BRepBuilderAPI_Transform(shell, trsf).Shape()
    _ = gp_Pnt  # (axis origin convenience for docstring geometry)
    return shell


def build_reducer_jacket(p: ReducerJacketParams) -> Any:
    """Return the CadQuery Shape of the conical reducer jacket."""
    try:
        import cadquery as cq  # noqa: F401 - ensure this env has the CAD stack
    except ImportError as exc:
        raise Cad3DError(
            "CadQuery not installed for 3D CAD; run under the global Python 3.13 stack"
        ) from exc
    raw = _cone_shell_shape(p.outer_radius_inlet_mm, p.outer_radius_outlet_mm,
                            p.inner_radius_inlet_mm, p.inner_radius_outlet_mm,
                            p.length_mm)
    return cq.Shape.cast(raw)


def export_reducer_jacket(p: ReducerJacketParams, out_path: str | Path,
                          product_name: str | None = None) -> dict[str, Any]:
    """Build the conical-shell jacket and export STEP AP214 (mm)."""
    try:
        import cadquery as cq
    except ImportError as exc:
        raise Cad3DError("CadQuery not installed") from exc

    raw = _cone_shell_shape(p.outer_radius_inlet_mm, p.outer_radius_outlet_mm,
                            p.inner_radius_inlet_mm, p.inner_radius_outlet_mm,
                            p.length_mm)
    shape = cq.Shape.cast(raw)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if product_name:
        from .step6d_bom import write_step

        write_step(shape, out, product_name)
    else:
        cq.exporters.export(shape, str(out), exportType="STEP", unit="MM")

    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props)
    volume = float(props.Mass())
    return {
        "family": "reducer",
        "solid": "cone_shell",
        "od_inlet_mm": round(p.od_inlet_mm, 4),
        "od_outlet_mm": round(p.od_outlet_mm, 4),
        "length_mm": round(p.length_mm, 4),
        "jacket_inner_radius_inlet_mm": round(p.inner_radius_inlet_mm, 4),
        "jacket_inner_radius_outlet_mm": round(p.inner_radius_outlet_mm, 4),
        "jacket_outer_radius_inlet_mm": round(p.outer_radius_inlet_mm, 4),
        "jacket_outer_radius_outlet_mm": round(p.outer_radius_outlet_mm, 4),
        "volume_mm3": round(volume, 4),
        "expected_volume_mm3": round(p.expected_volume_mm3(), 4),
        "volume_deviation_frac": round((volume / max(p.expected_volume_mm3(), 1e-9) - 1.0), 6),
        "step_file": str(out),
        "step_bytes": out.stat().st_size,
    }


def reducer_3d_available(detail: dict) -> bool:
    return bool(detail
                and detail.get("od_inlet_mm")
                and detail.get("od_outlet_mm")
                and (detail.get("reducer_length_mm") or detail.get("length_mm")))