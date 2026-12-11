"""Phase 3b — Deterministic insulation-material and thickness selection.

Backs step 3 of the client workflow (AI-assisted design) with a transparent,
offline, reproducible engineering model:

- A material catalogue with maximum service temperature and thermal
  conductivity (mineral wool, elastomeric foam, ceramic fiber, silica fiber,
  glass fiber).
- ``select_material`` picks the first catalogue material whose max service
  temperature clears the equipment operating temperature.
- The recommended insulation thickness is sized so that, in steady state, the
  jacket **outer surface temperature** reaches a target value (touch-safe /
  condensation-safe), using the standard cylindrical conduction + convection
  model for a pipe:

      q' = (T_hot - T_amb) / ( ln(r2/r1)/(2 pi k) + 1/(2 pi r2 h) )
      T_s = T_amb + q' / (2 pi r2 h)

  ``t`` is found by bisection so that ``T_s == target_surface_c``.

This is an engineering design aid (sizing + material suggestion), not a CFD /
transient simulation — the client can pass the resulting geometry and material
tag into SolidWorks for full thermal simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Units: conductivity W/(m.K); max_service_c = sustained service ceiling.
MATERIALS: dict[str, dict[str, Any]] = {
    "elastomeric_foam": {
        "max_service_c": 110.0, "k_w_mk": 0.037,
        "density_kg_m3": 65.0, "notes": "flexible foam; condensation control",
    },
    "mineral_wool": {
        "max_service_c": 650.0, "k_w_mk": 0.040,
        "density_kg_m3": 90.0, "notes": "general purpose; medium-high temp",
    },
    "glass_fiber": {
        "max_service_c": 540.0, "k_w_mk": 0.045,
        "density_kg_m3": 60.0, "notes": "standard HVAC to hot process",
    },
    "ceramic_fiber": {
        "max_service_c": 1260.0, "k_w_mk": 0.12,
        "density_kg_m3": 130.0, "notes": "high temp; furnaces / exhausts",
    },
    "silica_fiber": {
        "max_service_c": 1450.0, "k_w_mk": 0.18,
        "density_kg_m3": 150.0, "notes": "extreme temp; metallic melts",
    },
}

# catalogue ordering matters: first entry whose ceiling clears the temp wins.
_ORDER = ["elastomeric_foam", "mineral_wool", "glass_fiber", "ceramic_fiber", "silica_fiber"]


@dataclass(slots=True)
class ThermalSpec:
    material: str
    max_service_c: float
    conductivity_w_mk: float
    thickness_mm: float
    outer_surface_c: float
    outer_diameter_mm: float
    recommended: bool


def select_material(operating_temp_c: float, preferred: str | None = None) -> str:
    """Return a catalogue material rated for ``operating_temp_c``."""
    if preferred and preferred in MATERIALS:
        return preferred
    for name in _ORDER:
        if operating_temp_c <= MATERIALS[name]["max_service_c"]:
            return name
    # beyond catalogue ceiling -> closest tolerance above the required temp
    return _ORDER[-1]


def _surface_temp(t_m: float, r1_m: float, k: float, t_hot: float,
                  t_amb: float, h: float) -> float:
    r2: float = r1_m + t_m
    r_cond: float = math.log(r2 / r1_m) / (2.0 * math.pi * k)
    r_conv: float = 1.0 / (2.0 * math.pi * r2 * h)
    q_l: float = (t_hot - t_amb) / (r_cond + r_conv)
    return t_amb + q_l / (2.0 * math.pi * r2 * h)


def recommended_thickness_mm(
    operating_temp_c: float,
    jack_inner_radius_mm: float,
    target_surface_c: float = 65.0,
    ambient_c: float = 25.0,
    h_w_m2k: float = 10.0,
    min_thickness_mm: float = 25.0,
    max_thickness_mm: float = 300.0,
    material: str | None = None,
) -> float:
    """Bisection on ``t`` so steady-state jacket surface temp == target.

    ``jack_inner_radius_mm`` is the jacket inner radius (= part OD/2 +
    clearance), around which the insulation is wrapped. All thicknesses below
    ``min_thickness_mm`` are pulled up to the minimum, so the result stays a
    practical, fabricatable value.
    """
    material = material or select_material(operating_temp_c)
    k = MATERIALS[material]["k_w_mk"]
    r1_m = max(jack_inner_radius_mm, 1e-3) / 1000.0

    lo, hi = 0.0, max_thickness_mm / 1000.0
    ts_0 = _surface_temp(0.0, r1_m, k, operating_temp_c, ambient_c, h_w_m2k)
    if ts_0 <= target_surface_c:
        t = min_thickness_mm / 1000.0
    else:
        # surface temp decreases with thickness; ensure hi actually cools enough
        for _ in range(400):
            mid = 0.5 * (lo + hi)
            if _surface_temp(mid, r1_m, k, operating_temp_c, ambient_c, h_w_m2k) > target_surface_c:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-4:
                break
        t = hi
    return max(t * 1000.0, min_thickness_mm)


def thermal_report(
    operating_temp_c: float,
    part_od_mm: float,
    clearance_mm: float = 10.0,
    target_surface_c: float = 65.0,
    ambient_c: float = 25.0,
    h_w_m2k: float = 10.0,
    min_thickness_mm: float = 25.0,
    preferred_material: str | None = None,
) -> dict[str, Any]:
    """Full deterministic spec for the K-JACKET thermal design."""
    material = select_material(operating_temp_c, preferred_material)
    inner_r = part_od_mm / 2.0 + clearance_mm
    t = recommended_thickness_mm(
        operating_temp_c, inner_r,
        target_surface_c=target_surface_c, ambient_c=ambient_c,
        h_w_m2k=h_w_m2k, min_thickness_mm=min_thickness_mm,
        material=material,
    )
    k = MATERIALS[material]["k_w_mk"]
    ts = _surface_temp(t / 1000.0, inner_r / 1000.0, k, operating_temp_c, ambient_c, h_w_m2k)
    kw = _ORDER.index(material)
    return {
        "operating_temp_c": operating_temp_c,
        "ambient_c": ambient_c,
        "target_surface_c": target_surface_c,
        "material": material,
        "material_max_service_c": MATERIALS[material]["max_service_c"],
        "conductivity_w_mk": k,
        "is_catalogue_ceiling": material == _ORDER[-1]
        and operating_temp_c > MATERIALS[material]["max_service_c"],
        "recommended_thickness_mm": round(t, 4),
        "computed_outer_surface_c": round(ts, 4),
        "jacket_inner_radius_mm": round(inner_r, 4),
        "final_outer_diameter_mm": round(2.0 * (inner_r + t), 4),
        "oversized": kw == len(_ORDER) - 1,
        "method": "ASME-style cylindrical steady-state sizing (design aid, not CFD)",
        "notes": MATERIALS[material]["notes"],
    }
