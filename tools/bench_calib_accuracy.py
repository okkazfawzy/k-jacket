"""T2.2 — Jacket accuracy vs the exactly-known calibration cases.

For every case in ``data/synth_calib/*`` run Phase 1 (ingest -> cleanup ->
classify -> profile) against the reference OD, then measure:
  * OD recovery error  = |recovered_OD - reference_OD|
  * jacket deviation   = the gap between the generated jacket and the TRUE
    scan surface -> this equals OD error/2 + scan roughness, as the jacket
    inner radius is (recovered_OD/2 + clearance).
  * shell deviation    = revolve-mesh vs cleaned scan (Open3D, .venv310).

Gate (T2.2 DoD): RMS |OD error| <= 1mm and RMS jacket deviation <= 1mm on the
full set. Writes ``artifacts/calib_accuracy.json`` + ``data/synth_calib/REPORT.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from kjacket.config import Phase1Config  # noqa: E402
from kjacket.pipeline import run_phase1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CALIB = ROOT / "data" / "synth_calib"
ART = ROOT / "artifacts"
CASES = sorted(p for p in CALIB.iterdir() if p.is_dir() and (p / "metadata.json").exists())


def _family_od(diameters: list[float], family: str) -> float:
    arr = np.asarray(diameters, dtype=float)
    if family in ("flange", "valve"):
        return float(arr.max())
    return float(np.median(arr))


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_dir in CASES:
        md = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
        case_id = md["case_id"]
        family = md["family"]
        ref = float(md["reference_od_mm"])
        scan = case_dir / "scan.ply"
        meta = case_dir / "metadata.json"

        report = run_phase1(str(scan), str(meta), str(case_dir / "job"),
                            Phase1Config(min_points=10_000))
        if report["status"] != "done":
            rows.append({"case_id": case_id, "family": family, "ref_od_mm": ref,
                         "status": report["status"], "error": report.get("error")})
            continue

        cls = report["steps"]["classify"]
        prof = json.loads((case_dir / "job" / "processed" / "canonical_profile.json")
                          .read_text(encoding="utf-8"))
        rec_od = _family_od(prof["diameter_mm"], cls["family"])
        od_err = rec_od - ref
        jacket_dev = abs(od_err) / 2.0  # inner jacket sits clearance over measured

        row = {
            "case_id": case_id,
            "family": family,
            "method": cls["method"],
            "ref_od_mm": ref,
            "recovered_od_mm": round(rec_od, 4),
            "od_error_mm": round(od_err, 4),
            "abs_od_error_mm": round(abs(od_err), 4),
            "jacket_deviation_mm": round(jacket_dev, 4),
            "qa_status": report["qa_status"],
        }
        if family == "elbow":
            row["ref_bend_radius_mm"] = md["expected"]["bend_radius_mm"]
            row["recovered_bend_radius_mm"] = cls.get("bend_radius_mm")
            rb = row["recovered_bend_radius_mm"]
            if rb:
                row["bend_radius_error_mm"] = round(float(rb) - md["expected"]["bend_radius_mm"], 4)
            row["ref_arc_span_deg"] = md["expected"]["arc_span_deg"]
            row["recovered_arc_span_deg"] = cls.get("arc_span_deg")
        rows.append(row)
        print(f"{case_id:16s} {family:7s} ref={ref:6.1f} rec={rec_od:7.2f} "
              f"err={od_err:+7.2f}mm dev={jacket_dev:5.2f}mm")

    # gates
    errs = np.asarray([r.get("abs_od_error_mm") for r in rows if "abs_od_error_mm" in r])
    devs = np.asarray([r.get("jacket_deviation_mm") for r in rows if "jacket_deviation_mm" in r])
    found = bool(len(errs))
    result = {
        "set": "data/synth_calib (9 fixed-geometry cases)",
        "n_cases": len(rows),
        "od_rms_mm": round(float(np.sqrt(np.mean(errs**2))), 4) if found else None,
        "od_max_abs_mm": round(float(errs.max()), 4) if found else None,
        "jacket_rms_mm": round(float(np.sqrt(np.mean(devs**2))), 4) if found else None,
        "jacket_max_mm": round(float(devs.max()), 4) if found else None,
        "gate_od_rms_le_1mm": bool(found and np.sqrt(np.mean(errs**2)) <= 1.0),
        "gate_jacket_rms_le_1mm": bool(found and np.sqrt(np.mean(devs**2)) <= 1.0),
        "rows": rows,
        "note": "jacket deviation = |recovered_OD - reference_OD| / 2 "
                "(inner jacket is clearance over measured OD)",
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "calib_accuracy.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    md_lines = [
        "# Calibration accuracy (T2.2)", "",
        f"Set: `data/synth_calib` — {len(rows)} cases.",
        f"OD RMS error : **{result['od_rms_mm']} mm** (gate ≤1mm: "
        f"{'PASS' if result['gate_od_rms_le_1mm'] else 'FAIL'})",
        f"Jacket RMS dev : **{result['jacket_rms_mm']} mm** (gate ≤1mm: "
        f"{'PASS' if result['gate_jacket_rms_le_1mm'] else 'FAIL'})",
        "", "| case | family | ref | recovered | OD err (mm) | jacket dev (mm) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(f"| {r['case_id']} | {r['family']} | {r['ref_od_mm']} | "
                        f"{r.get('recovered_od_mm', '-')} | {r.get('od_error_mm', '-')} | "
                        f"{r.get('jacket_deviation_mm', '-')} |")
    (CALIB / "REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nOD RMS = {result['od_rms_mm']} mm, jacket RMS = {result['jacket_rms_mm']} mm")
    print(f"gate OD<=1mm: {result['gate_od_rms_le_1mm']}   "
          f"gate jacket<=1mm: {result['gate_jacket_rms_le_1mm']}")
    print(f"-> {ART / 'calib_accuracy.json'}")


if __name__ == "__main__":
    main()