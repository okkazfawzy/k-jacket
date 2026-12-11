"""Shared data contracts for the K-JACKET pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(slots=True)
class ScanMetadata:
    """Normalized metadata contract read from raw/metadata.json.

    All optional fields default to ``None`` so a partial metadata file does
    not crash the pipeline; missing reference values emit QA warnings instead.
    """

    job_id: str = ""
    client_code: str | None = None
    equipment_type_hint: str = "unknown"
    calibration_source: str = "none"
    expected_pipe_outer_diameter_mm: float | None = None
    depth_unit_scale: float | None = None
    camera_model: str | None = None
    scan_mode: str = "scan"
    notes: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IngestResult:
    source_path: str
    vertices: int
    has_color: bool
    extents_mm: list[float]
    bounds_mm: list[list[float]]
    scale_factor: float
    reference_od_mm: float | None
    inferred_od_mm: float | None
    deferred_reference: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CleanupResult:
    input_points: int
    output_points: int
    removed_ratio: float
    mean_neighbor_distance_mm: float
    std_neighbor_distance_mm: float
    suggested_radius_mm: float
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ClassificationResult:
    part_family: Literal["sleeve", "flange", "valve", "elbow", "reducer", "unknown"]
    confidence: float
    axis: list[float]
    axis_source: str
    pipe_diameter_mm: float
    pipe_length_mm: float
    method: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProfileResult:
    z_min_mm: float
    z_max_mm: float
    slice_spacing_mm: float
    n_slices: int
    diameters: list[float]
    z_levels: list[float]
    bbox: list[list[float]]
    volume_mm3: float


@dataclass(slots=True)
class QaReport:
    status: Literal["pass", "warn", "fail"]
    gates: dict[str, dict[str, Any]] = field(default_factory=dict)
    summary: list[str] = field(default_factory=list)