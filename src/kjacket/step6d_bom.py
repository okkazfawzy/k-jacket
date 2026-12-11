"""T — STEP product metadata + BOM (material / thickness / thermal merge).

The STEP bodies are geometry-only by spec. B2.2 embeds the engineering identity
into the deliverable: a settable STEP product name (OCC ``write.step.product.name``
static, applied before ``STEPControl_Writer.Transfer`` — the only point OCCT
emits the product), plus a companion machine-readable BOM
``artifacts/bom.json`` carrying material / sheet thickness / clearance /
operating temperature / family / dimensions / volumes / deliverables paths.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config2 import Phase2Config


class BomError(RuntimeError):
    """Raised when STEP metadata / BOM assembly fails."""


def write_step(shape, out_path: str | Path, product_name: str | None = None) -> Path:
    """AP214 STEP export via OCC writer (default schema keeps AUTOMOTIVE_DESIGN).

    ``product_name`` is embedded as the STEP product identity when given:
    the static must be set before Transfer for OCCT to use it.
    """
    try:
        import cadquery as cq  # noqa: F401 - env check
        from OCP.Interface import Interface_Static
        from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    except ImportError as exc:
        raise BomError("CadQuery/OCP not installed for STEP export") from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    if product_name:
        ok = Interface_Static.SetCVal_s("write.step.product.name", product_name)
        if not ok:  # pragma: no cover - env-specific
            raise BomError(f"could not set STEP product name: {product_name!r}")
    status = writer.Transfer(shape.wrapped, STEPControl_AsIs, True)
    if status is None or int(status) != 1:
        raise BomError(f"STEP Transfer failed (status={status})")
    writer.Write(str(out))
    return out


def step_product_name(part: dict[str, Any], material: str | None = None) -> str:
    """Human-keyed, ASCII-only product name, e.g. ``KJ-ELBOW-114.3-90.0-R400``."""
    fam = str(part.get("family") or part.get("part_family") or "part").upper()
    bits = [f"KJ-{fam}"]
    if part.get("pipe_diameter_mm"):
        bits.append(f"OD{float(part['pipe_diameter_mm']):.1f}")
    if part.get("od_outlet_mm"):
        bits.append(f"OUT{float(part['od_outlet_mm']):.1f}")
    if part.get("arc_span_deg"):
        bits.append(f"S{float(part['arc_span_deg']):.0f}")
    if part.get("bend_radius_mm"):
        bits.append(f"R{float(part['bend_radius_mm']):.0f}")
    if material:
        bits.append(re.sub(r"[^A-Za-z0-9]", "", material.upper())[:24])
    return "-".join(bits)


@dataclass(slots=True)
class BomParts:
    """Inputs describing one job for BOM assembly."""

    classification: dict[str, Any]
    profile: dict[str, Any]
    jacket: dict[str, Any]          # step6_cad.jacket_report output
    section: Any                    # JacketSection (volume / area fallback)
    config: Phase2Config
    cad3d: dict[str, Any] | None = None
    thermal: dict[str, Any] | None = None
    deliverables: dict[str, Any] | None = None
    job_root: str | None = None


def build_bom(parts: BomParts) -> dict[str, Any]:
    """Assemble ``bom.json`` from a run's pieces."""
    cl = parts.classification or {}
    detail = cl.get("detail") or {}
    family = cl.get("part_family", "unknown")
    od = float(cl.get("pipe_diameter_mm") or 0.0)

    if family == "elbow":
        length_mm = float(detail.get("arc_length_mm") or cl.get("pipe_length_mm") or 0.0)
    elif family == "reducer":
        length_mm = float(detail.get("reducer_length_mm") or cl.get("pipe_length_mm") or 0.0)
    else:
        length_mm = float(cl.get("pipe_length_mm") or 0.0)

    volume_mm3 = None
    if parts.cad3d and parts.cad3d.get("volume_mm3"):
        volume_mm3 = float(parts.cad3d["volume_mm3"])
    elif parts.jacket:
        volume_mm3 = float(parts.jacket.get("volume_mm3") or 0.0)

    geometry = parts.cad3d.get("solid") if parts.cad3d else None
    thermal = parts.thermal
    material = (thermal or {}).get("material") or "unspecified"

    return {
        "doc": {"schema": "kjacket-bom-v1", "units": "mm", "job_root": parts.job_root},
        "product": {
            "name": step_product_name({**cl, **detail, "family": family,
                                       "pipe_diameter_mm": od, "geometry": geometry},
                                      material),
            "family": family,
            "geometry": geometry or ("rings" if parts.section else "unknown"),
        },
        "part": {
            "pipe_diameter_mm": round(od, 4) if od else None,
            "length_mm": round(length_mm, 4) if length_mm else None,
            "od_inlet_mm": _round(detail.get("od_inlet_mm")),
            "od_outlet_mm": _round(detail.get("od_outlet_mm")),
            "cone_half_angle_deg": _round(detail.get("cone_half_angle_deg")),
            "bend_radius_mm": _round(detail.get("bend_radius_mm")),
            "tube_radius_mm": _round(detail.get("tube_radius_mm")),
            "arc_span_deg": _round(detail.get("arc_span_deg")),
            "recommended_mitre_segments": detail.get("recommended_mitre_segments"),
        },
        "jacket": {
            "material": material,
            "sheet_thickness_mm": parts.config.thickness_mm,
            "clearance_mm": parts.config.clearance_mm,
            "outer_diameter_max_mm": _round(parts.jacket.get("jacket_outer_diameter_max_mm")),
            "outer_surface_area_mm2": round(float(parts.section.surface_area_mm2()), 4)
            if parts.section else None,
            "volume_mm3": round(volume_mm3, 4) if volume_mm3 else None,
        },
        "thermal": thermal,
        "deliverables": parts.deliverables or {},
    }


def _round(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return None