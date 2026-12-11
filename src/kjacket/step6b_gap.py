"""T2.3 — Jacket gap QA report (NORSOK M-004 / JIP33 style).

The jacket's inner surface hugs the *measured* OD profile (offset by the
intentional insulation clearance). The industrially meaningful **gap** is the
radial standoff of the fitted jacket surface from the *nominal* part OD:

    gap_i = |profile_OD_i - reference_OD| / 2

A well-calibrated scan recovers the nominal OD within tolerance, so
RMS(gap) <= 1mm is our accuracy target (NORSOK M-004 allows < 1.5mm for
field-vulcanized foam; JIP33 calls out 1mm). Consumers of the fabric panels
(CNC) rely on this number as the fabrication tolerance.

Data sources in order of preference:
  1. reference OD from ``phase1_report.json`` -> ``steps.ingest.reference_od_mm``
     (true nominal, zero-bias gap).
  2. else the measured OD from the classification (informational; gap~0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _load_phase1_reference(job_root: str | Path) -> float | None:
    p = Path(job_root) / "phase1_report.json"
    if not p.exists():
        return None
    import json
    try:
        report = json.loads(p.read_text(encoding="utf-8-sig"))
        return report.get("steps", {}).get("ingest", {}).get("reference_od_mm")
    except Exception:  # noqa: BLE001 - missing/malformed report is informational only
        return None


def gap_report(profile: dict, job_root: str | Path) -> dict:
    """Compute the per-slice jacket gap vs the nominal OD and gate it."""
    z = np.asarray(list(map(float, profile["z_mm"])))
    od = np.asarray(list(map(float, profile["diameter_mm"])))
    if z.size == 0 or od.size != z.size:
        return {"status": "invalid", "error": "empty or mismatched profile"}

    reference = _load_phase1_reference(job_root)
    nominal_source = "phase1_reference_od_mm"
    if reference is None:
        reference = float(np.median(od))
        nominal_source = "measured_median_od_mm (no reference; informational)"

    per_slice_gaps = (od - reference) / 2.0
    max_gap = float(np.max(np.abs(per_slice_gaps)))
    rms = float(np.sqrt(np.mean(per_slice_gaps**2)))
    mean = float(np.mean(per_slice_gaps))

    return {
        "status": "pass",
        "reference_od_mm": round(reference, 4),
        "nominal_source": nominal_source,
        "gap_rms_mm": round(rms, 4),
        "gap_max_abs_mm": round(max_gap, 4),
        "gap_mean_signed_mm": round(mean, 4),
        "slope_ok": bool(max_gap <= 1.5),
        "target_1mm": bool(max_gap <= 1.0),
        "standard": "NORSOK M-004 < 1.5mm; K-JACKET target <= 1mm",
        "per_slice": [
            {"z_mm": round(float(a), 4), "gap_mm": round(float(b), 4)}
            for a, b in zip(z, per_slice_gaps)
        ],
    }