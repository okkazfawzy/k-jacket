"""Pipeline configuration: single source of truth for all tunable thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Phase1Config:
    """All Phase 1 scalars and switches, centralised so the CLI and tests
    stay in sync and defaults are documented in one place."""

    # ingest
    voxel_size_mm: float | None = None          # optional pre-cleanup downsampling
    curvature_k: int = 16                       # k for surface-variation estimate
    keep_curvature_quantile: float = 0.90       # keep this frac of edge points

    # cleanup (step2)
    k_neighbors: int = 30                        # SOR k
    sor_alpha: float = 1.5                       # SOR std multiplier
    min_radius_neighbors: int = 15               # ROR min neighbours
    radius_mm: float | None = None               # None -> adaptive from NN stats

    # profile (step4)
    slice_spacing_mm: float = 5.0
    min_points_per_slice: int = 8

    # QA gates (step5)
    min_points: int = 50_000
    max_removed_ratio: float = 0.45
    scale_tolerance: float = 0.05

    # classification (step3): learned PointNet override (needs torch + checkpoint)
    use_ml_classifier: bool = False          # False -> pure geometric heuristic
    ml_model_path: str | None = None         # None -> models/kjacket_vfs.pt repo default

    # classification (step3b): geometric elbow (torus) detector
    enable_elbow: bool = True                # pre-pass that beats ML on bends
    elbow_min_confidence: float = 0.5
    elbow_robust_fit: bool = True            # iterative trimmed torus fit - handles
                                              # real data with attached stubs/flanges

    # classification (step3c): geometric reducer (cone) detector
    enable_reducer: bool = True              # pre-pass on PCA-aligned clouds
    reducer_min_confidence: float = 0.55

    def as_dict(self) -> dict[str, Any]:
        return {
            "voxel_size_mm": self.voxel_size_mm,
            "curvature_k": self.curvature_k,
            "keep_curvature_quantile": self.keep_curvature_quantile,
            "k_neighbors": self.k_neighbors,
            "sor_alpha": self.sor_alpha,
            "min_radius_neighbors": self.min_radius_neighbors,
            "radius_mm": self.radius_mm,
            "slice_spacing_mm": self.slice_spacing_mm,
            "min_points_per_slice": self.min_points_per_slice,
            "min_points": self.min_points,
            "max_removed_ratio": self.max_removed_ratio,
            "scale_tolerance": self.scale_tolerance,
            "use_ml_classifier": self.use_ml_classifier,
            "ml_model_path": self.ml_model_path,
            "enable_elbow": self.enable_elbow,
            "elbow_min_confidence": self.elbow_min_confidence,
            "elbow_robust_fit": self.elbow_robust_fit,
            "enable_reducer": self.enable_reducer,
            "reducer_min_confidence": self.reducer_min_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Phase1Config":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})