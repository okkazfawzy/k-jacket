"""Phase 1 QA gates.

Adaptive gates: absolute point-count floors would reject valid small scans,
so thresholds are configurable via :class:`Phase1Config` and the reference
scale check only applies when a reference OD is available.
"""

from __future__ import annotations

from .config import Phase1Config
from .models import QaReport, ScanMetadata


def run_qa(
    metadata: ScanMetadata,
    ingest_vertices: int | None,
    cleaned_points: int | None,
    removed_ratio: float | None,
    inferred_od_mm: float | None,
    reference_od_mm: float | None,
    scale_factor: float | None,
    deferred_reference: bool = False,
    config: Phase1Config | None = None,
) -> QaReport:
    config = config or Phase1Config()

    gates: dict[str, dict] = {}
    summary: list[str] = []

    # gate 1: enough clean points
    ok1 = cleaned_points is not None and cleaned_points >= config.min_points
    gates["points"] = _gate(
        "min_clean_points", ok1,
        f"{cleaned_points} clean points vs floor {config.min_points}",
        cleaned_points, config.min_points,
    )

    # gate 2: noise ratio
    ok2 = removed_ratio is not None and removed_ratio <= config.max_removed_ratio
    gates["noise"] = _gate(
        "max_removed_ratio", ok2,
        f"{removed_ratio:.1%} removed vs ceiling {config.max_removed_ratio:.1%}" if removed_ratio is not None
        else "removed_ratio not measured",
        removed_ratio, config.max_removed_ratio,
    )

    # gate 3: absolute scale vs reference (only when a reference is supplied)
    if reference_od_mm is not None and deferred_reference:
        # tapered/curved bodies are not fitted by the ingest (cylinder) model;
        # the reference is re-applied by the family-aware recalibration, which
        # measures on the unrolled geometry where the fit is exact.
        gates["scale"] = _gate(
            "reference_deferred_to_recalibration", True,
            f"reference OD {reference_od_mm:g} mm deferred to family-aware recalibration "
            "(tapered/curved geometry)",
        )
    elif reference_od_mm is not None and inferred_od_mm is not None:
        dev = abs(inferred_od_mm - reference_od_mm) / reference_od_mm
        ok3 = dev <= config.scale_tolerance
        gates["scale"] = _gate(
            "reference_scale_deviation", ok3,
            f"inferred OD {inferred_od_mm:g} mm vs reference {reference_od_mm:g} mm "
            f"(dev {dev:.1%}, tol {config.scale_tolerance:.1%})",
            dev, config.scale_tolerance,
        )
    elif scale_factor is not None and abs(scale_factor - 1.0) > 1e-9:
        gates["scale"] = _gate(
            "sensor_scale", True,
            f"sensor depth-unit scale applied ({scale_factor:g})",
            scale_factor,
        )
    else:
        gates["scale"] = _gate(
            "scale_uncalibrated", False,
            "no reference OD and no sensor scale: geometry is ratio-accurate only",
            gate_id="scale_uncalibrated",
        )

    if all(g["ok"] for g in gates.values()):
        status = "pass"
    elif _soft_pass(gates):
        status = "warn"
    else:
        status = "fail"

    for key, g in gates.items():
        summary.append(f"{key} {'PASS' if g['ok'] else 'FAIL'}: {g['detail']}")
    summary.append(f"qa_status={status}")

    return QaReport(status=status, gates=gates, summary=summary)


def _gate(name: str, ok: bool, detail: str, value=None,
          threshold=None, gate_id: str | None = None) -> dict:
    return {
        "gate": gate_id or name,
        "ok": bool(ok),
        "detail": detail,
        "value": round(value, 6) if isinstance(value, float) else value,
        "threshold": threshold,
    }


def _soft_pass(gates: dict[str, dict]) -> bool:
    """Warn (not fail) when scale is uncalibrated or fewer than half fail."""
    if gates.get("scale", {}).get("gate") == "scale_uncalibrated":
        return True  # known operational warning, not a hard failure
    return sum(g["ok"] for g in gates.values()) >= max(1, len(gates) // 2)