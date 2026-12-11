"""Phase 2 — surface reconstruction as a QA artifact.

The pipeline consumes ``clean_points.npy`` (already mm, axis-aligned; the part
axis is the local z = column 2, radial plane is x,y) and writes ``recon_mesh.ply``
plus deviation reports. STEP generation stays deterministic from the parametric
profile (see ``step6_cad``) — the mesh is a validation/visualization artifact.

Two methods (``kjacket recon --method ...``):
  - "revolve" (default): fit a B-spline radial profile r(z) from robust
    per-slice medians, then revolve it into a clean shell mesh. No Poisson
    interior fill, so the surface centers on the measured shell (zero bias)
    and shell deviation is dominated only by genuine scan roughness.
  - "poisson": classic Open3D Poisson volume reconstruction (fallback).

Requires Open3D (only in the Python 3.10 environment, ``.venv310``); the pure
profile-fit helpers (``_radial_profile``/``_fit_profile_spline``) are plain
numpy/scipy and run in any env.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ReconUnavailableError(RuntimeError):
    """Open3D is not importable in this environment."""


def _estimate_normals(pcd, radius=None, max_nn=30) -> None:
    import open3d as o3d

    if radius is None or radius <= 0:
        radius = 3.0 * _density_guess(pcd)
    try:
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, max_nn=max_nn))
        pcd.orient_normals_consistent_tangent_plane(k=max_nn // 2 + 1)
    except Exception:  # noqa: BLE001 - fall back to axis-aligned orientation
        pcd.orient_normals_to_align_with_direction([0.0, 0.0, 1.0])


def _density_guess(pcd) -> float:
    import numpy as np
    import open3d as o3d

    tree = o3d.geometry.KDTreeFlann(pcd)
    pts = np.asarray(pcd.points)
    idx = np.random.default_rng(0).choice(len(pts), size=min(2000, len(pts)), replace=False)
    ds = []
    for i in idx:
        _, neighbors, _ = tree.search_knn_vector_3d(pts[i], 8)
        if len(neighbors) > 1:
            dists = np.linalg.norm(pts[neighbors[1:]] - pts[i], axis=1)
            ds.append(float(np.median(dists)))
    return float(np.median(ds)) if ds else 1.0


def poisson_mesh(points: np.ndarray, depth: int = 9, radius: float | None = None,
                 crop_to_bbox: bool = True) -> tuple[object, dict]:
    """Return (mesh, stats). Requires Open3D."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ReconUnavailableError(
            "Open3D required for reconstruction; run via `.venv310` Python 3.10 "
            "(`\\.venv310\\Scripts\\python -m kjacket recon ...`)"
        ) from exc

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    if radius is None:
        radius = 3.0 * _density_guess(pcd)
    _estimate_normals(pcd, radius=radius)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth)
    # clip the low-density skirt that Poisson inflates near the surface.
    dens = np.asarray(densities)
    threshold = np.mean(dens) - 0.5 * (np.max(dens) - np.min(dens))
    vertices_to_remove = np.asarray(dens <= threshold).nonzero()[0]
    if len(vertices_to_remove):
        mesh.remove_vertices_by_index(vertices_to_remove)

    if crop_to_bbox:
        lo = pts.min(axis=0); hi = pts.max(axis=0)
        bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=lo, max_bound=hi)
        mesh = mesh.crop(bbox)

    mesh.compute_vertex_normals()

    stats = {
        "radius_mm": round(float(radius), 4),
        "depth": depth,
        "crop_to_bbox": crop_to_bbox,
        "input_points": int(len(pts)),
        "vertices": int(len(mesh.vertices)),
        "triangle_cells": int(len(mesh.triangles)),
    }
    return mesh, stats


def _radial_profile(points: np.ndarray, nbins: int = 256, pct_low: float = 0.05,
                    pct_high: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Robust axis-aligned radial profile r(z) from the cleaned shell points.

    The points are already axis-aligned (axis == local z, index 2; radial plane
    is x,y). For each axial bin we take the median radial percentile band so the
    profile follows the true surface instead of interior fill or outliers.
    Returns (z_centers, r_centers) of length <= nbins.
    """
    z = np.asarray(points[:, 2], dtype=np.float64)
    r = np.linalg.norm(points[:, :2], axis=1)
    zlo, zhi = float(z.min()), float(z.max())
    if zhi <= zlo:
        return np.array([zlo]), np.array([0.0])

    edges = np.linspace(zlo, zhi, min(nbins, len(z)) + 1)
    idx = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(edges) - 2)
    z_c, r_c = [], []
    for b in range(len(edges) - 1):
        mask = idx == b
        npts = int(mask.sum())
        if npts < 8:
            continue
        rs = r[mask]
        lo, hi = np.quantile(rs, [pct_low, pct_high])
        z_c.append(0.5 * (edges[b] + edges[b + 1]))
        r_c.append(float(np.median(rs[(rs >= lo) & (rs <= hi)])))
    if not z_c:
        z_c = [zlo]; r_c = [float(np.median(r))]
    return np.asarray(z_c), np.asarray(r_c)


def _fit_profile_spline(z_c, r_c, smoothing: float = 0.0, k: int = 3) -> object:
    """B-spline fit to the (z, r) profile (scipy). Returns a clamped callable.

    Queries outside ``[z_c.min(), z_c.max()]`` are clamped to the nearest curve
    value instead of extrapolating (BSpline polynomial extrapolation blows up).
    """
    from scipy.interpolate import make_interp_spline
    if z_c.size < k + 2:
        k = 1
    spl = make_interp_spline(z_c, r_c, k=k)
    zlo, zhi = float(z_c.min()), float(z_c.max())
    z_c = np.asarray(z_c, dtype=np.float64)

    def _eval(xq):
        t = np.asarray(xq, dtype=np.float64)
        return spl(np.clip(t, zlo, zhi))

    return _eval


def revolved_mesh(points: np.ndarray, axial_steps: int = 256, angular_steps: int = 128,
                  nbins: int = 256, smoothing: float = 0.0) -> tuple[object, dict]:
    """Build a clean revolved surface mesh from the axis-aligned shell points.

    Fits a B-spline radial profile r(z) from robust per-slice medians, then
    revolves it about the axis (z) into a structured quad->triangle mesh. This
    replaces the Poisson interior-fill artifact with a genuine shell surface,
    giving sub-mm shell deviation and a CAD-consistent mesh. Requires scipy
    (present in both Python envs).
    """
    import open3d as o3d

    z_c, r_c = _radial_profile(points, nbins=nbins)
    spline = _fit_profile_spline(z_c, r_c, smoothing=smoothing)
    z = np.linspace(float(z_c.min()), float(z_c.max()), axial_steps)
    rr = np.asarray(spline(z), dtype=np.float64)
    rr = np.maximum(rr, 1e-9)

    theta = np.linspace(0.0, 2.0 * np.pi, angular_steps, endpoint=False)
    cos, sin = np.cos(theta), np.sin(theta)
    # verts[i,j] = (x, y, z) with z along index 2, radial in x,y
    verts = np.empty((axial_steps, angular_steps, 3), dtype=np.float64)
    verts[:, :, 0] = rr[:, None] * cos[None, :]
    verts[:, :, 1] = rr[:, None] * sin[None, :]
    verts[:, :, 2] = z[:, None]

    triangles = []
    for i in range(axial_steps - 1):
        for j in range(angular_steps):
            jn = (j + 1) % angular_steps
            a = i * angular_steps + j
            b = i * angular_steps + jn
            c = (i + 1) * angular_steps + jn
            d = (i + 1) * angular_steps + j
            triangles.append((a, b, c))
            triangles.append((a, c, d))

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts.reshape(-1, 3))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
    mesh.compute_vertex_normals()

    stats = {
        "method": "revolved_spline",
        "axial_steps": int(axial_steps),
        "angular_steps": int(angular_steps),
        "input_points": int(len(points)),
        "vertices": int(len(mesh.vertices)),
        "triangle_cells": int(len(mesh.triangles)),
    }
    return mesh, stats


def shell_deviation(mesh, points: np.ndarray, quantiles=(0.5, 0.9, 0.99)) -> dict:
    """Radial deviation of the reconstructed shell surface vs the scanned points.

    The canonical profile carries raw scan noise; comparing mesh-to-scan tells
    how well the (cleaned) revolve surface reproduces the true measured shell.
    Points and mesh share the axis-aligned frame (axis = z, radial plane x,y).
    The surface's radial value at a point's z is interpolated from the mesh's
    axial-ring envelope. A negative mean = the surface sits slightly inside the
    scan (conservative, safe for a jacket with positive clearance).
    """
    import numpy as np

    verts = np.asarray(mesh.vertices)
    zcyl, rcyl = _mesh_ring_profile(verts)
    if zcyl.size < 2:
        return {"error": "mesh has no usable axial radii"}
    surface_wire = _fit_profile_spline(zcyl, rcyl)

    z = np.asarray(points[:, 2], dtype=np.float64)
    pr = np.linalg.norm(points[:, :2], axis=1)
    zlo, zhi = float(zcyl.min()), float(zcyl.max())
    keep = (z >= zlo) & (z <= zhi)
    if keep.sum() == 0:
        return {"error": "no scan points within mesh axial range"}
    zz = z[keep]; pp = pr[keep]
    sr = np.asarray(surface_wire(zz), dtype=np.float64)
    resid = pp - sr

    out = {
        "samples": int(len(zz)),
        "rms_mm": round(float(np.sqrt(np.mean(resid**2))), 4),
        "mean_mm": round(float(np.mean(resid)), 4),
    }
    for q in quantiles:
        out[f"p{int(q*100)}_abs_mm"] = round(float(np.quantile(np.abs(resid), q)), 4)
    out["coverage"] = round(float(keep.sum()) / max(1, len(z)), 4)
    return out


def _mesh_ring_profile(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(z, outer-radius) envelope from the revolve mesh's axial rings."""
    vz, vr = verts[:, 2], np.linalg.norm(verts[:, :2], axis=1)
    zlevels = np.unique(np.round(vz, decimals=9))
    # collapse to the max radius at each distinct axial level
    out_z, out_r = [], []
    for zl in zlevels:
        m = np.abs(vz - zl) <= 1e-8
        out_z.append(float(zl))
        out_r.append(float(np.max(vr[m])))
    arr = np.argsort(out_z)
    return np.asarray(out_z)[arr], np.asarray(out_r)[arr]


def radial_deviation(mesh, profile: dict) -> dict:
    """RMS of the shell radius vs the canonical profile.

    Poisson fills the hollow interior and caps open ends; those vertices are not
    surface samples. Deviation is therefore computed on a radial BAND
    (0.5R..1.6R of the expected shell radius, z within the profile range), so it
    measures genuine shell quality instead of interior fill.
    """
    verts = np.asarray(mesh.vertices)
    radii = np.linalg.norm(verts[:, :2], axis=1)

    zs = np.asarray(profile["z_mm"])
    ds = np.asarray(profile["diameter_mm"]) / 2.0
    zlo, zhi = float(zs.min()), float(zs.max())
    if zhi <= zlo:
        return {"error": "empty profile range"}

    idx = np.clip(np.searchsorted(zs, verts[:, 2], side="right") - 1, 0, len(zs) - 1)
    expected = ds[idx]
    band = (
        (radii >= 0.5 * expected) & (radii <= 1.6 * expected)
        & (verts[:, 2] >= zlo) & (verts[:, 2] <= zhi)
    )
    resid = radii[band] - expected[band]
    if len(resid) == 0:
        return {"error": "no vertices inside the shell band", "band_ratio": 0.0}

    return {
        "shell_samples": int(len(resid)),
        "band_ratio": round(float(len(resid)) / max(1, len(radii)), 4),
        "rms_mm": round(float(np.sqrt(np.mean(resid**2))), 4),
        "mean_mm": round(float(np.mean(resid)), 4),
        "p99_abs_mm": round(float(np.quantile(np.abs(resid), 0.99)), 4),
    }


def write_mesh_ply(mesh, out_path: str | Path) -> Path:
    import open3d as o3d

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out), mesh)
    return out