"""Step 1.3b — Reducer measurement unit (cone reducer from a Z-aligned cloud).

Pure functions for the second unit-by-unit family: a **pipe reducer** is a
truncated cone (or cone with cylindrical end stubs). Given the cloud already
aligned to its local Z axis (output of ``classify_cloud``), we slice it into
axial bands with the same shell estimator as ``step4_profile`` and detect a
smooth **monotonic radius ramp**:

  * taper ratio — the two end diameters must differ by a real taper
    (``_RATIO_MIN``);
  * ramp extent — the taper must cover a meaningful axial span;
  * ramp linearity — radius vs z on the taper (plateaus excluded) must sit on a
    straight fit (R² gate), so a valve body / irregular blob is rejected;
  * sign dominance — the significant slice-to-slice radius deltas must share one
    dominant sign (a straight tube barely changes; a flange/weld-bead rises
    then falls; a reducer only tapers).

End OD recovery is bias-free: the taper line is extrapolated to the axial
extremes (the exact tip of a cone), while a genuinely flat end stub keeps its
plateau median (real reducers often ship with cylindrical necks).

Output ``detail`` keys consumed downstream (``ClassificationResult.detail`` /
``step6c_cad3d.ReducerJacketParams``): ``od_inlet_mm``, ``od_outlet_mm``,
``reducer_length_mm``, ``cone_half_angle_deg`` and ``cone_slope_mm_per_mm``.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from .config import Phase1Config
from .step4_profile import _slice_diameters

# min ratio max-end / min-end diameter to call a taper a reducer
_RATIO_MIN = 1.10
# soft ceiling: pipe reducers rarely exceed 2.5:1 (guards against the fake
# ramp of a curved/partial cloud producing a 4-5x "reducer")
_RATIO_MAX = 2.5
# fraction of significant deltas that must share the dominant sign
_SIGN_DOM_MIN = 0.85
# min R^2 of the radius-vs-z straight fit on the ramp
_RAMP_R2_MIN = 0.75
# min axial fraction of the cloud occupied by the taper
_RAMP_FRAC_MIN = 0.20
# min absolute ramp length (mm)
_RAMP_LEN_MIN_MM = 60.0
# significant-delta noise floor, as a fraction of the median slice diameter
_DELTA_TOL_FRAC = 0.004
# std (mm) of the extreme-slice radii above which a plateau is NOT flat —
# below it the end reads as a cylindrical stub (use the plateau), above it the
# end is a pure cone tip (use the extrapolated taper line).
_END_FLAT_STD_MM = 0.30


def detect_reducer(points: np.ndarray,
                   config: Phase1Config | None = None) -> dict[str, Any] | None:
    """Return reducer detail if ``points`` (Z-aligned) is a convincing cone.

    ``None`` means "not a reducer" — the caller keeps its earlier family result.
    """
    config = config or Phase1Config()
    _dbg = lambda *a: __import__('builtins').open(r'E:\\poc\\.tmp\\probe_step3c.log','a',encoding='utf-8').write(' '.join(str(x) for x in a)+chr(10)).close() if False else print("[step3c]", *a) if os.environ.get("KJ_RED_DEBUG") else None  # noqa: E731
    z_levels, diameters = _slice_diameters(
        points, config.slice_spacing_mm, config.min_points_per_slice, family="sleeve"
    )
    if len(z_levels) < 8 or len(diameters) != len(z_levels):
        _dbg("reject: slices", len(z_levels))
        return None

    z = np.asarray(z_levels, dtype=float)
    d = np.asarray(diameters, dtype=float)
    r = d / 2.0
    med_d = float(np.median(d))
    if med_d <= 0:
        return None
    z_span = float(z[-1] - z[0])
    if z_span <= 0:
        return None

    # ---- sanity: some significant axial radius change must exist ----
    # 3-slice mean with VALID convolution (no zero-padding): numpy mode='same'
    # pads the edges with zeros, fabricating radius dips on the first/last
    # slices that would corrupt the end-flatness test.
    tol = _DELTA_TOL_FRAC * med_d / 2.0
    r_s = np.convolve(r, np.ones(3) / 3.0, mode="valid")
    z_s = z[1:-1]                      # align z_s with the smoothed radii
    sig = np.abs(np.diff(r_s)) > tol
    if int(sig.sum()) < max(3, 0.2 * (len(r_s) + 1)):
        _dbg("reject: sig", int(sig.sum()), "need", max(3, 0.2 * (len(r_s) + 1)), "med_d", med_d)
        return None

    # ---- rough end diameters (used to locate the taper band / sanity gate). The
    #      axial 2%/98% trim drops the partial tip bands, whose tiny medians
    #      pollute the tails and widen the band onto the flat runs. ----
    q02, q98 = np.quantile(z, [0.02, 0.98])
    d_t = d[(z >= q02) & (z <= q98)]
    n_tail = max(2, len(d_t) // 10)
    ds = np.sort(d_t)
    d_lo = float(np.median(ds[:n_tail]))
    d_hi = float(np.median(ds[-n_tail:]))
    od_inlet0 = max(d_lo, d_hi)
    od_outlet0 = min(d_lo, d_hi)
    if od_inlet0 <= 0 or od_inlet0 / od_outlet0 < _RATIO_MIN:
        _dbg("reject: ratio", od_inlet0, od_outlet0)
        return None

    # ---- taper band: smoothed radii strictly INSIDE the two end radii, so
    #      flat entry/exit stubs drop out of both ramp-extent and linearity.
    #      margin 10 % of the taper depth keeps real-cloud run noise out. ----
    r_lo, r_hi = od_outlet0 / 2.0, od_inlet0 / 2.0
    margin = 0.10 * (r_hi - r_lo)
    band = (r_s > r_lo + margin) & (r_s < r_hi - margin)
    if int(band.sum()) < max(3, 0.15 * len(r_s)):
        _dbg("reject: band small", int(band.sum()), "d_lo", d_lo, "d_hi", d_hi)
        return None
    # the taper band must be CONTIGUOUS: stray interior slices from a plateau
    # dip (real clouds) would span the whole axis and wreck the linear fit.
    b = band.astype(int)
    best, b0, b1 = 0, 0, -1
    start = None
    for i in range(len(b) + 1):
        on = i < len(b) and b[i] == 1
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best:
                best, b0, b1 = i - start, start, i - 1
            start = None
    if best < 3:
        _dbg("reject: no contiguous band")
        return None
    i0, i1 = b0, b1 + 1
    i0 = max(i0, 2)                 # keep a small margin off the smoothed ends
    i1 = min(i1, len(r_s) - 3)
    if i1 - i0 < 2:
        _dbg("reject: band tiny span")
        return None
    ramp_len = float(z_s[i1] - z_s[i0])
    if ramp_len < _RAMP_LEN_MIN_MM or ramp_len / max(z_span, 1e-9) < _RAMP_FRAC_MIN:
        _dbg("reject: ramp_len", ramp_len, "frac", ramp_len / max(z_span, 1e-9))
        return None

    # ---- ramp linearity + sign dominance ON THE TAPER BAND only ----
    rr = r_s[i0 : i1 + 1]
    zz = z_s[i0 : i1 + 1]
    slope, off = np.polyfit(zz, rr, 1) if len(zz) > 1 else (0.0, 0.0)
    corr = np.corrcoef(zz, rr)[0, 1] if len(zz) > 2 else 0.0
    r2 = float(corr * corr) if np.isfinite(corr) else 0.0
    if r2 < _RAMP_R2_MIN:
        _dbg("reject: r2", r2)
        return None

    drb = np.diff(rr)
    # ramp-step-aware threshold: above 0.8x of the noise floor AND above half
    # the per-slice ramp step (a gentle long cone moves < 1x the noise floor).
    step_per_slice = abs(slope) * float(np.median(np.diff(z_s))) if len(z_s) > 1 else 0.0
    sgb_floor = max(0.8 * tol, 0.5 * step_per_slice)
    sgb = np.abs(drb) > sgb_floor
    if int(sgb.sum()) < 3:
        return None
    pos = int((drb[sgb] > 0).sum())
    neg = int(sgb.sum() - pos)
    dom = max(pos, neg) / sgb.sum()
    if dom < _SIGN_DOM_MIN:
        _dbg("reject: dom", dom, "n", int(sgb.sum()), "r2", r2, "slope", slope)
        return None

    # ---- end ODs: when the region beyond the band is a SETTLED RUN (flat, radius
    #      spread small), the ramp ends at that run's constant radius - the run
    #      carries the reducer end OD on both sides. When the body instead keeps
    #      ramping toward the cloud extreme (clean cone tip), the ramp LINE at
    #      the extreme is used. Otherwise (run vs ramp-end mismatch, e.g. an
    #      attached pipe past a boss) the ramp line at the band edge is used.
    #      The far-edge partial slices (scan boundary) never influence these. ----
    depth_rad = abs(slope) * ramp_len

    def run_radius(side: int, i_edge: int) -> float:
        sel = r_s[:i_edge] if side < 0 else r_s[i_edge + 1:]
        if len(sel) < 4:
            return float("nan")
        lo = len(sel) // 5
        core = sel[lo: len(sel) - lo]
        if len(core) == 0:
            return float("nan")
        spread = float(np.std(core))
        if spread > 0.35 * max(depth_rad, 1e-9):
            return float("nan")              # not a settled run
        # quantile (75 % big / 25 % small) so undersized partial-edge slices
        # cannot drag the run radius down/up
        return float(np.quantile(core, 0.75 if side > 0 else 0.25))

    def end_radius(side: int, i_edge: int) -> float:
        line_edge = float(abs(slope * z_s[i_edge] + off))
        sel = r_s[:i_edge] if side < 0 else r_s[i_edge + 1:]
        zsel = z_s[:i_edge] if side < 0 else z_s[i_edge + 1:]
        z_out = float(np.percentile(zsel, 1.0 if side < 0 else 99.0))
        line_ext = float(abs(slope * z_out + off))
        far_half = max(1, len(sel) // 3)
        far = sel[-far_half:] if side < 0 else sel[:far_half]
        zfar = zsel[-far_half:] if side < 0 else zsel[:far_half]
        # 1) the DISCRIMINATOR = the FAR-third MEDIAN radius vs the extrapolated
        #    ramp line at the cloud extreme (line_ext), as a RATIO (radius /
        #    line_ext) - scale-invariant, one constant, no slope polyfit (which
        #    inverts on voxelized tips: clean far-third slope reads ~0 and a
        #    stub plateau reads stronger). VERIFIED on the real clouds: clean
        #    far-third median sits ON the ramp line all the way to the extreme
        #    (ratio ~ 0.96-1.0, far third still ramps -> CLEAN TIP, extend to
        #    line_ext). A reducer with end stubs settles FLAT before the
        #    extreme, so its far-edge radius hangs well BELOW line_ext (ratio
        #    ~ 0.946 < 0.955). One ratio, not a tolerance or a slope, forks.
        # FOLD A (user-approved): fork on the LENGTH of the voxelized
        #   beyond region.  A short beyond (len(zfar) <= 3) means the
        #   extreme voxelization dies out immediately past the band, so
        #   no settled far third ever forms and the plateau statistics are
        #   meaningless -- the extreme IS the cone tip, so the extrapolated
        #   ramp line is the correct end radius (tip-extend).
        #   A long beyond keeps the existing symmetric-band ratio gate
        #   below (that path handles flat end stubs).
        if len(zfar) <= 3:
            _dbg(f"end side={side:+d} FOLD-A short-beyond tip-extend "
                 f"line_ext={line_ext:.1f} (len(zfar)={len(zfar)}: no far "
                 f"third forms -> tip IS the ramp extreme)")
            return line_ext

        if len(zfar) > 3:
            far_q = float(np.quantile(far, 0.5))
            ratio = far_q / line_ext if line_ext != 0.0 else 0.0
            _dbg(f"end side={side:+d} ramp slope={slope:.3f} off={off:.1f}"
                 f" depth_rad={depth_rad:.1f} line_ext={line_ext:.1f}"
                 f" far_q={far_q:.1f} ratio={ratio:.3f} gate={0.950 <= ratio <= 1.045}")
            if 0.950 <= ratio <= 1.045:
                _dbg(f"end side={side:+d} tip-extend line_ext={line_ext:.1f}"
                     f" (far_q={far_q:.1f}, ratio={ratio:.3f})")
                return line_ext              # clean cone tip: far third ramps
        # 2) settled plateau: flat end stub / boss run carries the end OD. Use
        #    run_radius over the whole beyond region (it already discards the
        #    far-edge partial slices + keeps the near-band trim).
        run = run_radius(side, i_edge)
        if np.isfinite(run) and abs(run - line_edge) <= max(depth_rad, 6.0):
            _dbg(f"end side={side:+d} run {run:.1f} ~ line_edge {line_edge:.1f}")
            return run                       # stub/boss settled run
        _dbg(f"end side={side:+d} ramp-end line_edge={line_edge:.1f} run={run:.1f}")
        return line_edge                     # ramp end, or cloud edge

    r_small_od = end_radius(-1, i0) * 2.0
    r_big_od = end_radius(+1, i1) * 2.0
    od_inlet = max(r_small_od, r_big_od)
    od_outlet = min(r_small_od, r_big_od)
    _dbg("od_inlet", round(od_inlet, 1), "od_outlet", round(od_outlet, 1),
         "from", round(r_small_od, 1), round(r_big_od, 1))
    if od_inlet <= 0 or od_outlet <= 0:
        return None
    ratio = od_inlet / od_outlet
    if ratio < _RATIO_MIN or ratio > _RATIO_MAX:
        _dbg("reject: od ratio", round(ratio, 2))
        return None

    # ---- end reversal gate: a true reducer's radius stays monotone across the
    #      whole body - the extreme regions must NOT swell above the small-end
    #      ramp start nor dive below the big-end ramp end, except for > 50 % of
    #      the slices. A curved tube cut obliquely fakes a rising ramp that
    #      humps past the ramp-end back down toward the OTHER arm -> rejected.
    #      The single far-edge slice (partial band at the scan boundary) is
    #      always excluded from the extremum so real reducers keep their run. ----
    lim = max(0.25 * depth_rad, 4.0)
    reg_a = r_s[:i0]                       # small-side: before the ramp
    if len(reg_a) > 2:
        core = reg_a[1:]
        hi = core[core > r_s[i0] + lim]
        if len(hi) / len(core) >= 0.50:
            _dbg("reject: small-side swell", len(hi), "/", len(core), "r_start", round(r_s[i0], 1))
            return None
    reg_b = r_s[i1 + 1:]                   # big-side: after the ramp
    if len(reg_b) > 5:
        core = reg_b[:-1]                  # drop the far-edge partial slice
        lim_b = max(0.25 * depth_rad, 4.0)
        lo = core[core < r_s[i1] - lim_b]
        if len(lo) / len(core) >= 0.30:
            _dbg("reject: big-side dive under ramp-end", len(lo), "/", len(core),
                 "r_end", round(r_s[i1], 1))
            return None

    length = float(np.percentile(z, 99.5) - np.percentile(z, 0.5))
    half_angle_deg = float(math.degrees(math.atan(abs(slope)))) if abs(slope) > 0 else 0.0
    detection_conf = float(np.clip(
        0.45 + 0.25 * r2 + 0.15 * min(1.0, (od_inlet / max(od_outlet, 1e-9) - 1.0) / 0.5)
        + 0.15 * dom,
        0.0, 0.99,
    ))
    return {
        "od_inlet_mm": round(od_inlet, 4),
        "od_outlet_mm": round(od_outlet, 4),
        "reducer_length_mm": round(length, 4),
        "cone_half_angle_deg": round(half_angle_deg, 4),
        "cone_slope_mm_per_mm": round(abs(float(slope)), 6),
        "ramp_span_frac": round(ramp_len / max(z_span, 1e-9), 4),
        "profile_r2": round(r2, 4),
        "dominant_sign_fraction": round(dom, 4),
        "confidence": round(detection_conf, 4),
        "method": "cone-taper",
    }


def try_classify_reducer(points: np.ndarray,
                         config: Phase1Config | None = None) -> dict[str, Any] | None:
    """Wrapper used by the pipeline: returns reducer detail or ``None``."""
    red = detect_reducer(points, config)
    if red is None:
        return None
    cfg = config or Phase1Config()
    if red["confidence"] < cfg.reducer_min_confidence:
        return None
    return red
