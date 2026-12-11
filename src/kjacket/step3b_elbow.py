"""Step 1.3b — Elbow (bend) detection and torus -> cylinder unrolling.

An elbow is a sector of a canal surface: a torus of centerline (bend) radius
``Rc`` and tube radius ``r``. The straight-axis K-JACKET pipeline (revolve
profile -> jacket -> flatten) cannot represent it directly, but two facts make
detection and reuse exact:

1. **Planarity** — a bend lies almost entirely in one plane; a least-squares
   plane fit leaves a residual out-of-plane thickness ≈ ``2r``, small versus
   the in-plane extent ≈ ``2(Rc + r)``.

2. **Torus -> cylinder unwrap** — the map
       (u, v, w)  ->  (rho - Rc,  w,  Rc * (theta - theta0))
   (signed in-plane tube coordinate, out-of-plane coordinate, arc length) is a
   diffeomorphism of the torus surface onto a straight circular cylinder of
   radius ``r`` and length ``Rc * theta_span``. So the unrolled cloud IS a
   straight pipe — profile, jacket CAD and flattening run unchanged, and the
   flat panels are bent + mitred along ``Rc`` at assembly like standard
   segmented (mitre) elbow jackets.

Detection = plane fit + polar annulus fit (median-radius-per-angle refined for
the true arc centre), with guard rails that reject every other family:
straight pipes/flanges/valves either fill the whole 360° disc, or have
``Rc ≈ r``, or a non-constant radial midline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import Phase1Config
from .models import ClassificationResult


@dataclass(slots=True)
class ElbowResult:
    plane_normal: np.ndarray            # unit vector of the bending plane (out-of-plane)
    u_axis: np.ndarray                  # first in-plane basis vector (unit)
    v_axis: np.ndarray                  # second in-plane basis vector (unit)
    center: np.ndarray                  # arc centre in (u, v) coordinates
    centerline_radius_mm: float         # bend radius  Rc
    tube_radius_mm: float               # tube radius  r  (OD/2)
    theta0: float                       # arc parameter of the bend start (rad)
    theta_span_rad: float               # total bend angle (rad)
    coverage: float                     # fraction of arc occupied by points (0..1)
    w_thickness: float                  # out-of-plane spread (mm)
    inplane_extent: float               # in-plane extent (mm)
    confidence: float
    detail: dict[str, Any]

    @property
    def od_mm(self) -> float:
        return 2.0 * self.tube_radius_mm

    @property
    def arc_length_mm(self) -> float:
        return self.centerline_radius_mm * self.theta_span_rad


_MEDIAN_BINS = 90
_RATIO_EDGE = 1.2       # Rc / r below this looks like a straight pipe (real short elbows reach 1.4)
_RATIO_UPPER = 30.0     # Rc / r above this ≈ "essentially straight" (bend too large)
_SPAN_MIN_DEG = 10.0
_SPAN_MAX_DEG = 300.0
_PLANAR_TOL = 1.35      # w_thickness / (2r) tolerance for noise + attached stubs
_TORUS_REL_MAX = 0.15   # RMS circle-fit residual in (rho, w) as a fraction of r (real data)
_TUBE_RADIUS_REL_VAR = 0.05  # along-arc stdev of the 3D tube radius / mean:
                              # a real elbow keeps a constant cross-section; a cone
                              # (reducer) tapers along the arc and must not win.
_CONF_MIN = 0.45


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (normal, w_thickness, inplane_extent) of the least-squares plane."""
    center = points.mean(axis=0)
    cov = (points - center).T @ (points - center) / len(points)
    _, eigvecs = np.linalg.eigh(cov)          # columns ascending
    n = eigvecs[:, 0]
    w = (points - center) @ n
    thickness = float(np.percentile(w, 99) - np.percentile(w, 1))
    inplane = float(np.sqrt(
        np.ptp(((points - center) @ eigvecs[:, 1])) ** 2 +
        np.ptp(((points - center) @ eigvecs[:, 2])) ** 2))
    return n, thickness, inplane


def _median_radius_per_angle(u: np.ndarray, v: np.ndarray, cx: float, cy: float):
    ang = np.arctan2(v - cy, u - cx)
    rad = np.hypot(u - cx, v - cy)
    edges = np.linspace(-np.pi, np.pi, _MEDIAN_BINS + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    idx = np.digitize(ang, edges) - 1
    idx = np.clip(idx, 0, _MEDIAN_BINS - 1)
    med = np.full(_MEDIAN_BINS, np.nan)
    for b in range(_MEDIAN_BINS):
        sel = rad[idx == b]
        if len(sel) >= 4:
            med[b] = float(np.median(sel))
    return mids, med, ang, rad, idx


def _circle_fit(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
    """Kasa (algebraic) circle fit -> ``(cx, cy, R)``.

    For an annulus of centreline radius ``Rc`` and tube radius ``r`` the fitted
    *centre* is the true arc centre with good accuracy for full circles; for a
    partial arc it is used only as a search seed.
    """
    A = np.stack([u, v, np.ones_like(u)], axis=1)
    coef, *_ = np.linalg.lstsq(A, -(u ** 2 + v ** 2), rcond=None)
    cx, cy = -coef[0] / 2.0, -coef[1] / 2.0
    radius = float(np.sqrt(max(coef[2] + cx ** 2 + cy ** 2, 0.0)))
    return float(cx), float(cy), radius


def _torus_circle_fit(rho: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """Circle fit in (rho, w) space -> ``(Rc, zc, r)``.

    For the CORRECT arc centre the point set ``(rho, w)`` collapses onto a
    single circle of radius ``r`` centred at ``(Rc, 0)``. The Kasa fit is run on
    mean-centred coordinates: ``rho`` carries a large offset ``Rc`` versus the
    circle diameter ``2r`` which otherwise makes the design matrix near-singular
    and wildly inflates ``r``.
    """
    rm = float(np.mean(rho))
    wm = float(np.mean(w))
    rc = rho - rm
    wc = w - wm
    A = np.stack([rc, wc, np.ones_like(rc)], axis=1)
    coef, *_ = np.linalg.lstsq(A, -(rc ** 2 + wc ** 2), rcond=None)
    Rc = rm - coef[0] / 2.0
    zc = wm - coef[1] / 2.0
    r = float(np.sqrt(max((coef[0] / 2.0) ** 2 + (coef[1] / 2.0) ** 2 - coef[2], 0.0)))
    return float(Rc), float(zc), r


def _torus_residual(c: tuple, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
    cx, cy = c
    rho = np.hypot(u - cx, v - cy)
    Rc, zc, r = _torus_circle_fit(rho, w)
    if r <= 0.0 or Rc <= 0.0:
        return float("inf")
    d = np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r
    return float(np.mean(d ** 2))


def _fit_arc_centre(u: np.ndarray, v: np.ndarray, w: np.ndarray):
    """Estimate the torus arc centre ``(cx, cy)``.

    The arc centre of a partial bend often lies OUTSIDE the cloud bounding box
    (for a 45° bend it sits up to ``~Rc`` away from the cloud). A coarse polar
    search around the cloud centroid over candidate radii 0..6x extent finds the
    right basin; Nelder-Mead then refines it. The objective is how well the
    (rho, w) profile collapses to a single circle (Kasa, mean-centred).
    """
    from scipy.optimize import minimize

    ubar = float(np.mean(u))
    vbar = float(np.mean(v))
    extent = float(max(np.ptp(u), np.ptp(v)))
    rlim = 6.0 * extent  # arc centre must stay within this disk of the centroid
    stride = max(1, len(u) // 8000)
    us, vs, ws = u[::stride], v[::stride], w[::stride]

    def obj(c):
        # huge-circle (line-fit) degeneracy guard: keep the centre bounded
        d2 = (c[0] - ubar) ** 2 + (c[1] - vbar) ** 2
        if d2 > rlim * rlim:
            return 1.0e12 + d2
        return _torus_residual(c, us, vs, ws)

    coords = []
    for rr in (0.0, 0.75, 1.5, 2.5, 4.0, 6.0):
        rad = rr * 0.5 * extent
        for a in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
            coords.append((ubar + rad * math.cos(a), vbar + rad * math.sin(a)))
    best = min((obj(c), c[0], c[1]) for c in coords)
    if not math.isfinite(best[0]) or best[0] >= 1.0e11:
        return float("nan"), float("nan"), float("inf")

    res = minimize(obj, np.array(best[1:]), method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-9, "maxiter": 400,
                            "initial_simplex": _initial_simplex(best[1], best[2], 0.05 * extent)})
    return float(res.x[0]), float(res.x[1]), float(res.fun)


def _initial_simplex(cx: float, cy: float, h: float) -> np.ndarray:
    return np.array([[cx, cy], [cx + h, cy], [cx, cy + h]])


def _robust_torus_fit(
    u: np.ndarray, v: np.ndarray, w: np.ndarray,
    outer: int = 2, inner: int = 3, keep_frac: float = 0.65,
    min_pts: int = 200,
):
    """Iteratively trimmed torus fit.

    Real scans of elbows carry attached straight stubs, weld beads and
    neighbouring fittings that do not lie on the bend torus; a single fit over
    the whole cloud inflates ``r`` and the residual. Here we fit, drop the
    worst-residual fraction, refit, and periodically re-estimate the arc centre
    on the inliers.

    Returns ``(cx, cy, Rc, zc, r, torus_rel, inlier_mask)`` or ``None``.
    """
    n_all = len(u)
    if n_all < min_pts:
        return None
    cx, cy, _ = _fit_arc_centre(u, v, w)
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    rho = np.hypot(u - cx, v - cy)
    Rc, zc, r = _torus_circle_fit(rho, w)
    if not (math.isfinite(Rc) and math.isfinite(r)) or Rc <= 0.0 or r <= 0.0:
        return None
    mask = np.ones(n_all, dtype=bool)
    k = min(n_all, max(min_pts, int(round(keep_frac * n_all))))
    for _ in range(outer):
        for _ in range(inner):
            d = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r)
            thr = float(np.partition(d, k - 1)[k - 1])
            new_mask = d <= thr
            if new_mask.sum() < min_pts:
                break
            mask = new_mask
            rho = np.hypot(u - cx, v - cy)
            Rc, zc, r = _torus_circle_fit(rho[mask], w[mask])
            if not (math.isfinite(Rc) and math.isfinite(r)) or Rc <= 0.0 or r <= 0.0:
                return None
        um, vm, wm = u[mask], v[mask], w[mask]
        cx2, cy2, _ = _fit_arc_centre(um, vm, wm)
        if not (math.isfinite(cx2) and math.isfinite(cy2)):
            break
        cx, cy = cx2, cy2
        rho = np.hypot(u - cx, v - cy)
        Rc, zc, r = _torus_circle_fit(rho[mask], w[mask])
        if not (math.isfinite(Rc) and math.isfinite(r)) or Rc <= 0.0 or r <= 0.0:
            return None
    d_all = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r)
    rms = float(np.sqrt(np.mean(d_all[mask] ** 2)))
    return (float(cx), float(cy), float(Rc), float(zc), float(r),
            rms / max(r, 1e-9), mask)


def _covered_arc(ang: np.ndarray, idx: np.ndarray,
                 rad: np.ndarray) -> tuple[float, float, float]:
    """Contiguous θ run containing the mode bin -> (start, span, coverage)."""
    counts = np.bincount(idx, minlength=_MEDIAN_BINS).astype(float)
    peak = counts.max()
    if peak <= 0:
        return 0.0, 0.0, 0.0
    thresh = 0.25 * peak
    active = counts >= thresh
    if not active.any():
        return 0.0, 0.0, 0.0
    start = int(active.argmax())
    size = 1
    step = 1
    # largest contiguous run around the peak (wrap around)
    best = 1
    for d_start in range(_MEDIAN_BINS):
        if not active[d_start]:
            continue
        s = d_start
        cnt = 0
        for k in range(_MEDIAN_BINS):
            b = (s + k) % _MEDIAN_BINS
            if not active[b]:
                break
            cnt += 1
        if cnt > best:
            best = cnt
            start = s
    span = best / _MEDIAN_BINS * 2.0 * np.pi
    theta0 = start / _MEDIAN_BINS * 2.0 * np.pi - np.pi
    coverage = best / max(1, _MEDIAN_BINS)
    return theta0, span, coverage


def _measured_bend_angle(
    u: np.ndarray, v: np.ndarray, w: np.ndarray,
    theta0: float, span: float, n_bins: int = 12, min_pts: int = 30,
) -> tuple[float, float, int]:
    """Physical bend angle from cross-section centroids along the arc.

    The fitted torus can have a huge ``Rc`` that locally approximates a straight
    pipe or a cone, so its fitted span is not trustworthy. Here we instead bin
    the on-tube points by their in-plane angle, take the centroid of each bin
    (a point on the tube centerline), and sum the turning of the centroid
    polyline. A real elbow turns by its bend angle; a straight pipe / reducer
    turns by ~0 degrees regardless of the fitted torus.

    Returns ``(bend_deg, consistency, used_bins)`` where consistency is
    ``|signed_total| / sum(|turn|)`` (1.0 for a clean monotone arc).
    """
    if not (math.isfinite(theta0) and math.isfinite(span)) or span <= 1e-6:
        return 0.0, 0.0, 0
    two_pi = 2.0 * np.pi
    delta = (np.arctan2(v, u) - theta0 + np.pi) % two_pi - np.pi  # signed offset
    keep = (delta >= -0.02) & (delta <= span + 0.02)
    if keep.sum() < n_bins * min_pts:
        return 0.0, 0.0, 0
    pf, uf, vf, wf = delta[keep], u[keep], v[keep], w[keep]
    edges = np.linspace(0.0, span, n_bins + 1)
    idx = np.clip(np.digitize(pf, edges) - 1, 0, n_bins - 1)
    cents = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() < min_pts:
            continue
        cents.append((float(uf[m].mean()), float(vf[m].mean()), float(wf[m].mean())))
    if len(cents) < 4:
        return 0.0, 0.0, len(cents)
    c = np.asarray(cents)
    d = np.diff(c, axis=0)
    norms = np.linalg.norm(d, axis=1)
    d = d[norms > 1e-9]
    if len(d) < 3:
        return 0.0, 0.0, len(cents)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    turns = []
    for i in range(len(d) - 1):
        a, b = d[i], d[i + 1]
        cross = float(a[0] * b[1] - a[1] * b[0])
        dot = float(np.clip(a @ b, -1.0, 1.0))
        turns.append(math.atan2(cross, dot))
    turns = np.asarray(turns)
    total = float(np.sum(turns))
    abs_sum = float(np.sum(np.abs(turns)))
    consistency = abs(total) / abs_sum if abs_sum > 1e-9 else 0.0
    return float(math.degrees(abs(total))), consistency, len(cents)


def _best_bend_plane(points: np.ndarray,
                     ) -> tuple[np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
    """Pick the bending plane normal of the cloud.

    For well-separated covariance eigenvalues the min-variance eigenvector is
    the plane normal. For SHORT bends (45°/22.5°) the two smallest eigenvalues
    almost degenerate and PCA freely mixes the true normal with the in-plane
    tube direction — so we sweep normals in that degenerate subspace and rank
    each candidate plane by its torus collapse quality (cheap polar search).
    Returns ``(n, w_thickness, inplane_extent, (e_arc, e_cross))``.
    """
    center = points.mean(axis=0)
    cov = (points - center).T @ (points - center) / len(points)
    evals, evecs = np.linalg.eigh(cov)          # ascending
    e0, e1, e2 = evecs[:, 0], evecs[:, 1], evecs[:, 2]
    stride = max(1, len(points) // 5000)
    P = points[::stride] - center

    def _plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Two orthonormal vectors spanning the plane ⊥ n."""
        dots = np.array([abs(n @ evecs[:, i]) for i in range(3)])
        order = np.argsort(dots)
        e1 = evecs[:, order[0]]
        e2 = np.cross(n, e1)
        e2 = e2 / max(np.linalg.norm(e2), 1e-12)
        return e1, e2

    def score(n: np.ndarray) -> float:
        ea, eb = _plane_basis(n)
        u = P @ ea
        v = P @ eb
        w = P @ n
        ub, vb = float(u.mean()), float(v.mean())
        ext = max(float(np.ptp(u)), float(np.ptp(v)), 1.0)
        best = float("inf")
        for rad in (0.0, 0.75 * ext, 1.5 * ext):
            for a in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
                c = (ub + rad * math.cos(a), vb + rad * math.sin(a))
                r0 = _torus_residual(c, u, v, w)
                if r0 < best:
                    best = r0
        return best

    ranked = []
    _NAN = float("nan")
    for psi in np.linspace(0.0, np.pi, 40, endpoint=False):
        ranked.append((score(math.cos(psi) * e0 + math.sin(psi) * e1), psi))
    for ev in [e0, e1, e2]:
        ranked.append((score(ev), _NAN))
    ranked.sort(key=lambda t: t[0])
    narrowed = []
    for s, psi0 in ranked[:4]:
        if math.isfinite(psi0):
            vals = [(score(math.cos(psi) * e0 + math.sin(psi) * e1), psi)
                    for psi in psi0 + np.linspace(-np.pi / 32, np.pi / 32, 17, endpoint=False)]
            narrowed.append(min(vals))
    for ev in [e0, e1, e2]:
        narrowed.append((score(ev), _NAN))
    best_psi = min(narrowed, key=lambda t: t[0])[1]
    if not math.isfinite(best_psi):
        n = [e0, e1, e2][min(range(3), key=lambda i: score([e0, e1, e2][i]))]
    else:
        n = math.cos(best_psi) * e0 + math.sin(best_psi) * e1

    e1_basis, e2_basis = _plane_basis(n)
    w = (points - center) @ n
    thickness = float(np.percentile(w, 99) - np.percentile(w, 1))
    inplane = float(np.sqrt(
        np.ptp((points - center) @ e1_basis) ** 2 +
        np.ptp((points - center) @ e2_basis) ** 2))
    return n, thickness, inplane, (e1_basis, e2_basis)


def detect_elbow(points: np.ndarray, config: Phase1Config | None = None) -> ElbowResult | None:
    """Return the torus parameters of an elbow cloud, or ``None`` if the
    geometry is not a convincing bend (straight pipe, flange, valve, ...)."""
    cfg = config or Phase1Config()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 200:
        return None

    n, w_thick, in_extent, (e_arc, e_cross) = _best_bend_plane(pts)
    center = pts.mean(axis=0)
    u = (pts - center) @ e_arc
    v = (pts - center) @ e_cross
    w = (pts - center) @ n

    if cfg.elbow_robust_fit:
        robust = _robust_torus_fit(u, v, w)
        if robust is None:
            return None
        cx, cy, Rc, zc, r, torus_rel, _inliers = robust
        fit_residual = (torus_rel * r) ** 2
    else:
        cx, cy, fit_residual = _fit_arc_centre(u, v, w)
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return None
        rho0 = np.hypot(u - cx, v - cy)
        Rc, zc, r = _torus_circle_fit(rho0, w)

    rho = np.hypot(u - cx, v - cy)
    if not (math.isfinite(Rc) and math.isfinite(r)) or Rc <= 0.0 or r <= 0.0:
        return None
    if Rc < _RATIO_EDGE * r:
        # straight pipe / revolve body: centreline ≈ tube radius
        return None
    if Rc > _RATIO_UPPER * r:
        # Rc/r > 30  ≈  "essentially straight"  (real elbows are up to ~20r = 10D)
        return None

    # points ON the tube band (fractional r tolerance) — everything else is junk
    band = np.abs(np.sqrt((rho - Rc) ** 2 + (w - zc) ** 2) - r) <= 1.5 * r
    if band.sum() < 0.4 * len(pts):
        return None

    # a bend has a CONSTANT cross-section along the arc; a conical surface
    # (reducer) tapers, so the 3D tube radius drifts along the "arc" and this
    # must NOT be read as an elbow (unit precedence: reducer detector takes it).
    rt = np.sqrt((rho[band] - Rc) ** 2 + (w[band] - zc) ** 2)
    rt_mean = float(np.median(rt))
    if rt_mean <= 0.0 or float(np.std(rt)) / rt_mean > _TUBE_RADIUS_REL_VAR:
        return None
    du = u[band] - cx
    dv = v[band] - cy
    ang = np.arctan2(dv, du)
    rad = np.hypot(du, dv)
    edges = np.linspace(-np.pi, np.pi, _MEDIAN_BINS + 1)
    idx = np.clip(np.digitize(ang, edges) - 1, 0, _MEDIAN_BINS - 1)
    theta0, span, coverage = _covered_arc(ang, idx, rad)

    span_deg = math.degrees(abs(span)) % 360.0
    if not (_SPAN_MIN_DEG <= span_deg <= _SPAN_MAX_DEG):
        # full-360 disc (flange) or near-straight run
        return None

    tube_rad = r
    w_ratio = w_thick / max(2.0 * tube_rad, 1e-9)
    if w_ratio > _PLANAR_TOL:
        return None  # too much out-of-plane spread for a thin bend

    # hard gate: a real torus collapses to ONE circle in (rho, w) space with
    # RMS < 10% of the tube radius; straight pipes / random blobs never do.
    torus_rel = float(np.sqrt(max(fit_residual, 0.0))) / max(tube_rad, 1e-9)
    if torus_rel > _TORUS_REL_MAX:
        return None

    # confidence: torus-likeness, Rc/r margin, planarity, arc coverage.
    # (absolute span does NOT drive confidence — 22.5° and 180° bends are both
    # legit; span is gated only for straight-too / full-circle too.)
    ratio_score = 1.0 / (1.0 + math.exp(-2.0 * (Rc / tube_rad - 1.6)))
    planar_score = 1.0 / (1.0 + math.exp(6.0 * (w_ratio - 0.85)))
    torus_score = 1.0 / (1.0 + 8.0 * torus_rel)
    confidence = min(1.0, 0.30 * ratio_score + 0.30 * torus_score
                     + 0.20 * planar_score + 0.20 * coverage)
    if confidence < _CONF_MIN:
        return None

    return ElbowResult(
        plane_normal=n,
        u_axis=e_arc,
        v_axis=e_cross,
        center=np.array([cx, cy]),
        centerline_radius_mm=float(Rc),
        tube_radius_mm=tube_rad,
        theta0=theta0,
        theta_span_rad=abs(span),
        coverage=coverage,
        w_thickness=w_thick,
        inplane_extent=in_extent,
        confidence=round(min(1.0, max(0.0, confidence)), 4),
        detail={
            "bend_radius_mm": round(float(Rc), 4),
            "tube_radius_mm": round(tube_rad, 4),
            "arc_span_deg": round(span_deg, 2),
            "arc_start_deg": round(math.degrees(theta0) % 360.0, 2),
            "coverage_fraction": round(coverage, 4),
            "w_thickness_mm": round(w_thick, 4),
            "inplane_extent_mm": round(in_extent, 4),
            "recommended_mitre_segments": max(2, int(math.ceil(span_deg / 22.5))),
            "torus_residual_rel": round(float(torus_rel), 6),
            "method": "torus-polar-unwrap",
        },
    )


def unroll_elbow(points: np.ndarray, elbow: ElbowResult) -> np.ndarray:
    """Map the elbow cloud to a straight cylinder of radius ``r``, axis Z,
    length ``Rc * theta_span`` (arc length)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c0 = pts.mean(axis=0)
    u = (pts - c0) @ elbow.u_axis
    v = (pts - c0) @ elbow.v_axis
    w = (pts - c0) @ elbow.plane_normal
    cx, cy = elbow.center
    du = u - cx
    dv = v - cy
    rho = np.hypot(du, dv)
    th = np.arctan2(dv, du)
    z = elbow.centerline_radius_mm * (th - elbow.theta0)
    return np.stack([rho - elbow.centerline_radius_mm, w, z], axis=1)


def elbow_axis(elbow: ElbowResult) -> np.ndarray:
    """Unit direction of the unrolled Z axis in the ORIGINAL coordinate frame
    (= tangent of the arc at the bend start)."""
    t = np.array([-math.sin(elbow.theta0), math.cos(elbow.theta0)])
    return elbow.u_axis * t[0] + elbow.v_axis * t[1]


def try_classify_elbow(points: np.ndarray, hint: str = "unknown",
                       config: Phase1Config | None = None
                       ) -> tuple[ClassificationResult, np.ndarray] | None:
    """Return ``(result, unrolled_points)`` if the cloud is a convincing bend."""
    config = config or Phase1Config()
    if not config.enable_elbow:
        return None
    elbow = detect_elbow(points, config)
    if elbow is None or elbow.confidence < config.elbow_min_confidence:
        return None

    aligned = unroll_elbow(points, elbow)
    axis = elbow_axis(elbow)
    detail = dict(elbow.detail)
    detail["hint"] = (hint or "unknown").lower()
    result = ClassificationResult(
        part_family="elbow",
        confidence=elbow.confidence,
        axis=[round(float(x), 6) for x in axis],
        axis_source="elbow-arc",
        pipe_diameter_mm=round(elbow.od_mm, 4),
        pipe_length_mm=round(elbow.arc_length_mm, 4),
        method="elbow-torus",
        detail=detail,
    )
    return result, aligned