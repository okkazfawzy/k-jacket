"""Step 1.1 — Ingest and scale calibration.

Loads a raw scan (mesh or point cloud), applies a globally consistent unit
scale, and — when a reference object is available — checks the absolute
scale against ``expected_pipe_outer_diameter_mm``.

This module is pure: it returns (scaled_points, IngestResult) and never
writes files. Persistence is owned by the pipeline orchestrator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from .models import IngestResult, ScanMetadata

# ── PCD loader (trimesh has no native PCD reader) ────────────────────────────

def _load_pcd(path: str | Path) -> trimesh.PointCloud:
    """Read an ASCII or binary PCD v0.7 file into a trimesh.PointCloud.

    Handles the two PCD modes most scanners emit:
      - DATA ascii : whitespace-separated xyz rows (most common)
      - DATA binary: fixed-stride float32 (24-byte) records

    The POINT_CLOUD loader in trimesh does not cover PCD, so this is a
    self-contained reader that keeps the rest of the pipeline unchanged.
    """
    src = Path(path)
    if not src.exists():
        raise IngestError(f"PCD not found: {src}")

    data_mode = None
    header: dict[str, object] = {}
    with src.open("rb") as fh:
        for _ in range(64):  # header is always ≤ 11 lines in PCD spec
            line = fh.readline()
            if not line:
                break
            tokens = line.decode("ascii", errors="ignore").strip().split()
            if not tokens:
                continue
            key = tokens[0].upper()
            if key == "DATA":
                data_mode = tokens[1].lower()
                break
            if key in ("FIELDS", "SIZE", "TYPE", "COUNT"):
                header[key] = tokens[1:]

        if data_mode == "ascii":
            data_block = fh.read()
            rows = []
            for line in data_block.decode("ascii", errors="ignore").splitlines():
                vals = line.split()
                if len(vals) >= 3:
                    rows.append([float(vals[0]), float(vals[1]), float(vals[2])])
            pts = np.array(rows, dtype=np.float64)

        elif data_mode in ("binary", "binary_compressed"):
            if data_mode == "binary_compressed":
                raise IngestError("PCD binary_compressed is not yet supported; "
                                  "convert to ASCII or binary first")
            # stride = sum(int(s) for s in header["SIZE"])  if SIZE header exists
            sizes = [int(s) for s in header.get("SIZE", [4, 4, 4])]
            fields = header.get("FIELDS", ["x", "y", "z"])
            stride = sum(sizes)
            field_offsets = [sum(sizes[:i]) for i in range(len(fields))]
            xyz_idx = [fields.index(f) for f in ("x", "y", "z") if f in fields]
            if len(xyz_idx) < 3:
                raise IngestError(f"PCD missing x/y/z fields: {fields}")
            raw = fh.read()
            n_records = len(raw) // stride
            if n_records == 0:
                raise IngestError("PCD binary contains no records")
            buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_records, stride)
            # extract each xyz as float32 at its offset
            xs = np.frombuffer(buf[:, field_offsets[xyz_idx[0]]:field_offsets[xyz_idx[0]]+4].copy(), dtype="<f4")
            ys = np.frombuffer(buf[:, field_offsets[xyz_idx[1]]:field_offsets[xyz_idx[1]]+4].copy(), dtype="<f4")
            zs = np.frombuffer(buf[:, field_offsets[xyz_idx[2]]:field_offsets[xyz_idx[2]]+4].copy(), dtype="<f4")
            pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64), zs.astype(np.float64)])
        else:
            raise IngestError(f"PCD DATA mode '{data_mode}' not supported")

    if len(pts) == 0:
        raise IngestError("PCD file contains no valid xyz records")
    return trimesh.PointCloud(vertices=pts)


class IngestError(Exception):
    """Raised when the scan cannot be loaded."""


def _axis_extent(points: np.ndarray) -> float:
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    return float(np.max(hi - lo))


def _axis_perpendicular_diameter(points: np.ndarray) -> float:
    """Robust pipe diameter estimate: dominant-axis PCA, median radial width."""
    center = np.median(points, axis=0)
    cov = (points - center).T @ (points - center) / len(points)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    axis = axis / np.linalg.norm(axis)
    along = (points - center) @ axis
    perp = points - center - np.outer(along, axis)
    radii = np.linalg.norm(perp, axis=1)
    return float(2.0 * np.median(radii))


# axial (end-median - mid-median) radius / median radius above which the body is
# a monotonic taper (reducer/cone) and the reference-OD calibration — a cylinder
# model — must be skipped so the cone's geometry is not rescaled. 0 for a
# cylinder/flange/elbow (axially constant radius).
_RADIAL_SPREAD_MAX = 0.12


def _axial_radius_spread(points: np.ndarray) -> float:
    """How monotonic the body's radius is along the axis (0 = axially flat).

    ``max(end medians) - middle median`` over the radius, normalised by the
    median radius. Robust to scan outliers (radius band [5%, 95%] is kept) and
    to every legitimately radial-spread family: a flange's rim is present at
    all axial positions (end == mid), an elbow unrolls to a constant-radius
    cylinder (end == mid) — only a taper (reducer/cone) makes the ENDS bigger
    than the MIDDLE.
    """
    center = np.median(points, axis=0)
    cov = (points - center).T @ (points - center) / len(points)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    axis = axis / np.linalg.norm(axis)
    along = (points - center) @ axis
    radii = np.linalg.norm(points - center - np.outer(along, axis), axis=1)
    r_med = float(np.median(radii))
    if r_med <= 0:
        return float("inf")
    q5, q95 = np.quantile(radii, [0.05, 0.95])
    keep = (radii >= q5) & (radii <= q95)
    a = along[keep]
    r = radii[keep]
    r_end = max(float(np.median(r[a <= np.quantile(a, 0.10)])),
                float(np.median(r[a >= np.quantile(a, 0.90)])))
    q40, q60 = np.quantile(a, [0.40, 0.60])
    r_mid = float(np.median(r[(a >= q40) & (a <= q60)]))
    return float((r_end - r_mid) / r_med)


def compute_scale_factor(points: np.ndarray, metadata: ScanMetadata):
    """Return (scale_factor, measured_od_mm, inferred_od_mm, reference_od_mm, warnings, deferred).

    Scale semantics: spatial point units are multiplied by ``scale_factor``
    to recover millimetres. Priority:

    1. ``depth_unit_scale`` from the sensor metadata (authoritative when set).
    2. Reference-object calibration: scale is fitted so the scan's pipe outer
       diameter matches ``expected_pipe_outer_diameter_mm``. For tapered or
       curved bodies the fit is a cylinder model and is **deferred** to the
       downstream (unrolled, family-aware) recalibration instead.
    3. Uncalibrated (scale = 1, scan treated as millimetre-normalised).
    """
    warnings: list[str] = []
    deferred: bool = False

    max_extent = _axis_extent(points)
    if max_extent <= 0:
        raise IngestError("model has zero extent")

    diameter_mm: float | None = None
    inferred_od_mm: float | None = None

    if metadata.depth_unit_scale is not None and metadata.depth_unit_scale not in (0, 1):
        scale = float(metadata.depth_unit_scale)
        if metadata.expected_pipe_outer_diameter_mm:
            inferred_od_mm = round(_axis_perpendicular_diameter(points) * scale, 4)
    elif metadata.expected_pipe_outer_diameter_mm:
        spread = _axial_radius_spread(points)
        if spread > _RADIAL_SPREAD_MAX:
            # reference-OD calibration is a cylinder model: rescaling a conical
            # (reducer) or curved (elbow, pre-unroll) body to the nominal OD
            # corrupts the taper geometry, so tapered/curved bodies keep their
            # (mm-normalised) units and hand the reference to the recalibration.
            scale = 1.0
            diameter_mm = float(metadata.expected_pipe_outer_diameter_mm)
            inferred_od_mm = None
            deferred = True
            warnings.append(
                f"axial radius spread {spread:.2f} > {_RADIAL_SPREAD_MAX}: tapered/curved body, "
                "reference-OD calibration deferred to family-aware recalibration"
            )
        else:
            measured_od = _axis_perpendicular_diameter(points)
            scale = float(metadata.expected_pipe_outer_diameter_mm) / measured_od
            diameter_mm = float(metadata.expected_pipe_outer_diameter_mm)
            inferred_od_mm = measured_od * scale
            warnings.append(
                f"reference calibration applied (expected OD {metadata.expected_pipe_outer_diameter_mm} mm)"
            )
    else:
        scale = 1.0
        warnings.append("no calibration reference; scan assumed millimetre-normalised")

    return scale, diameter_mm, inferred_od_mm, metadata.expected_pipe_outer_diameter_mm, warnings, deferred


def load_mesh(scan_path: str | Path) -> trimesh.Trimesh | trimesh.PointCloud:
    """Load a mesh or point cloud, flattening Scenes to their densest geometry."""
    src = Path(scan_path)
    if not src.exists():
        raise IngestError(f"scan not found: {src}")
    if src.suffix.lower() == ".pcd":
        return _load_pcd(src)
    try:
        loaded = trimesh.load(str(src), force=None)
    except Exception as exc:  # noqa: BLE001 - surface loader errors to user
        raise IngestError(f"failed to load scan: {exc}") from exc

    if hasattr(loaded, "geometry"):  # Scene -> take densest geometry
        geoms = [g for g in loaded.geometry.values() if hasattr(g, "vertices")]
        if not geoms:
            raise IngestError("scan Scene contains no mesh/point geometries")
        loaded = max(geoms, key=lambda g: len(g.vertices))

    if not hasattr(loaded, "vertices") or len(loaded.vertices) == 0:
        raise IngestError("scan contains no vertices")
    return loaded


def _scanned_vertices(mesh) -> np.ndarray:
    pts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        raise IngestError("scan contains no vertices")
    return pts


def _has_color(mesh) -> bool:
    try:
        vis = getattr(mesh, "visual", None)
        if vis is None:
            return False
        return len(getattr(vis, "vertex_colors", [])) > 0
    except Exception:  # noqa: BLE001
        return False


def ingest_scan(scan_path: str | Path, metadata: ScanMetadata) -> tuple[np.ndarray, IngestResult]:
    """Scale-normalise a scan to millimetres.

    Returns ``(scaled_points, IngestResult)``. Pure w.r.t. disk I/O.
    """
    mesh = load_mesh(scan_path)
    vertices = _scanned_vertices(mesh)

    scale, ref_od, inferred_od, expected_od, warnings, deferred = compute_scale_factor(
        vertices, metadata
    )
    pts = vertices * scale

    result = IngestResult(
        source_path=str(Path(scan_path).resolve()),
        vertices=int(len(pts)),
        has_color=_has_color(mesh),
        extents_mm=[round(float(e), 4) for e in (pts.max(axis=0) - pts.min(axis=0))],
        bounds_mm=[
            [round(float(v), 4) for v in pts.min(axis=0)],
            [round(float(v), 4) for v in pts.max(axis=0)],
        ],
        scale_factor=round(float(scale), 6),
        reference_od_mm=round(ref_od, 4) if ref_od is not None else None,
        inferred_od_mm=round(inferred_od, 4) if inferred_od is not None else None,
        deferred_reference=bool(deferred),
        warnings=warnings,
    )
    return pts, result