"""Phase 2 configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass

from typing import Any


@dataclass(slots=True)
class Phase2Config:
    clearance_mm: float = 10.0        # jacket gap over the measured OD (insulation etc.)
    thickness_mm: float = 2.0         # jacket shell wall thickness
    axial_cover_mm: float = 0.0       # extend jacket beyond the measured axial extent
    step_extension_mm: float = 0.0    # reserved: stepped-jacket extension (future)
    decimate_mm: float = 0.0       # merge tol; 0 = full profile resolution

    def as_dict(self) -> dict[str, Any]:
        return {
            "clearance_mm": self.clearance_mm,
            "thickness_mm": self.thickness_mm,
            "axial_cover_mm": self.axial_cover_mm,
            "decimate_mm": self.decimate_mm,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Phase2Config":
        cfg = cls()
        if not raw:
            return cfg
        for k in ("clearance_mm", "thickness_mm", "axial_cover_mm", "decimate_mm"):
            if k in raw and raw[k] is not None:
                setattr(cfg, k, float(raw[k]))
        return cfg