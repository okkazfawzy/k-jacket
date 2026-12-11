"""Phase 1 pipeline orchestrator.

Owns all persistence: loads metadata, runs the four pure step modules,
writes per-step artifacts to ``processed/`` and a consolidated report to
``phase1_report.json``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import Phase1Config
from .io import ensure_job_layout, load_metadata, to_dict, write_json
from .step1_ingest import ingest_scan
from .step2_cleanup import cleanup_cloud
from .step3_classify import classify_cloud
from .step3b_elbow import try_classify_elbow
from .step3c_reducer import try_classify_reducer
from .step4_profile import build_profile
from .step5_qa import run_qa


def _classify_points(points, hint, config):
    """Elbow pre-pass + PCA/ML, then reducer (cone) refinement.

    Candidates: a flanged reducer is often mislabelled flange/valve by the
    base classifier, so the reducer refinement runs on every family the
    elbow pre-pass does not already decisively win and whose profile can
    still hide a monotonic taper. If both the reducer and the elbow pass
    fire, the higher confidence wins (a reducer cone with bolt flanges can
    mislead the torus fit).
    """
    elbow = try_classify_elbow(points, hint, config)

    if not config.use_ml_classifier:
        result, aligned = classify_cloud(points, hint, config)
    else:
        try:  # noqa: SIM105 - ImportError here just means no torch in this env
            from .ml_classify import classify_cloud_ml

            return classify_cloud_ml(points, model_path=config.ml_model_path, hint=hint)
        except Exception as exc:  # noqa: BLE001 - graceful geometric fallback
            result, aligned = classify_cloud(points, hint, config)
            result.detail["ml_fallback"] = f"{type(exc).__name__}: {exc}"

    if config.enable_reducer:
        red = try_classify_reducer(aligned, config)
        if red is not None:
            from .models import ClassificationResult

            detail = dict(red)
            detail["hint"] = (hint or "unknown").lower()
            red_conf = red["confidence"]
            elbow_conf = elbow[0].confidence if elbow is not None else None
            if elbow is None or red_conf >= elbow_conf:
                return ClassificationResult(
                    part_family="reducer",
                    confidence=red_conf,
                    axis=result.axis,
                    axis_source=result.axis_source,
                    pipe_diameter_mm=round(red["od_inlet_mm"], 4),
                    pipe_length_mm=round(red["reducer_length_mm"], 4),
                    method=red["method"],
                    detail=detail,
                ), aligned

    if elbow is not None:
        return elbow

    return result, aligned


def _step_status(func, *args, **kwargs):
    """Run a step, returning (ok, payload) with error captured."""
    try:
        payload = func(*args, **kwargs)
        return True, payload
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        return False, str(exc)


def _run_measurement_pass(
    scaled_points: np.ndarray,
    hint: str,
    config: Phase1Config,
):
    """subsample(if active) -> cleanup -> classify -> profile for one scale pass."""
    step_input = scaled_points
    subsample_stats = None

    if config.voxel_size_mm:
        from .step0_subsample import voxel_downsample

        step_input, subsample_stats = voxel_downsample(
            scaled_points,
            config.voxel_size_mm,
            curvature_k=config.curvature_k,
            keep_curvature_quantile=config.keep_curvature_quantile,
            config=config,
        )

    clean_points, cleanup = cleanup_cloud(step_input, config)
    classification, aligned = _classify_points(clean_points, hint, config)
    profile = build_profile(aligned, config, classification.part_family)
    return step_input, clean_points, aligned, cleanup, classification, profile, subsample_stats


def _recorrection_factor(profile, family: str, reference_od_mm, config,
                         classification=None) -> float | None:
    """k = reference / measured-OD when out of tolerance, else None.

    The measured OD estimator is family-aware: sleeves are shells whose median
    slice diameter is noise-robust, flanges/valves expose bores so the widest
    (hull) slice is the correct jacket-fit reference, and **reducers** compare
    against their recovered big-end (inlet) OD — the cylinder-median mix that a
    cone's taper produces must never trigger a scale correction.
    """
    if not reference_od_mm or not profile.diameters:
        return None
    if family == "reducer" and classification is not None:
        measured_od = float((classification.detail or {}).get("od_inlet_mm")
                            or np.median(profile.diameters))
    elif family in ("flange", "valve"):
        measured_od = float(np.max(profile.diameters))
    else:
        measured_od = float(np.median(profile.diameters))
    if measured_od <= 0:
        return None
    if abs(measured_od / reference_od_mm - 1.0) <= config.scale_tolerance:
        return None
    return reference_od_mm / measured_od


def run_phase1(
    scan: str,
    metadata_path: str,
    job_root: str,
    config: Phase1Config | None = None,
) -> dict:
    """Run the full Phase 1 pipeline; returns the consolidated report dict."""
    config = config or Phase1Config()
    started = time.time()
    md = load_metadata(metadata_path)
    layout = ensure_job_layout(job_root)
    job_id = md.job_id or Path(scan).stem
    report = {
        "job_id": job_id,
        "job_root": str(layout["root"]),
        "scan": str(Path(scan).resolve()),
        "config": config.as_dict(),
        "started": started,
        "status": "running",
        "steps": {},
    }

    # step 1.1: ingest + scale calibration
    ok, payload = _step_status(ingest_scan, scan, md)
    if not ok:
        return _finish_failed(report, "ingest", payload, started)
    scaled_points, ingest = payload
    np.save(layout["processed"] / "scaled_points.npy", scaled_points)
    write_json(layout["processed"] / "ingest.json", to_dict(ingest))
    report["steps"]["ingest"] = {
        "ok": True,
        "vertices": ingest.vertices,
        "warnings": ingest.warnings,
        "scale_factor": ingest.scale_factor,
        "inferred_od_mm": ingest.inferred_od_mm,
        "reference_od_mm": ingest.reference_od_mm,
        "deferred_reference": ingest.deferred_reference,
    }

    # step 1.2-1.4: downsampling -> cleanup -> classify -> profile (first pass)
    step_input, clean_points, aligned, cleanup, classification, profile, subsample_stats = \
        _run_measurement_pass(scaled_points, md.equipment_type_hint, config)

    # two-pass scale recalibration: hull-based outer OD corrects bore-biased
    # ingest medians (flange discs, hollow parts) when the reference is known.
    recal = None
    reference_od = ingest.reference_od_mm or md.expected_pipe_outer_diameter_mm
    k = _recorrection_factor(profile, classification.part_family, reference_od, config,
                             classification)
    if k is not None:
        scaled_points = scaled_points * k
        step_input, clean_points, aligned, cleanup, classification, profile, subsample_stats = \
            _run_measurement_pass(scaled_points, md.equipment_type_hint, config)
        od_after = float(max(profile.diameters) if classification.part_family in ("flange", "valve")
                         else np.median(profile.diameters))
        recal = {
            "scale_correction": round(float(k), 6),
            "od_after_mm": round(od_after, 4),
            "reference_od_mm": float(reference_od),
        }

    np.save(layout["processed"] / "scaled_points.npy", scaled_points)
    write_json(layout["processed"] / "ingest.json", to_dict(ingest))
    report["steps"]["ingest"] = {
        "ok": True,
        "vertices": ingest.vertices,
        "warnings": ingest.warnings,
        "scale_factor": ingest.scale_factor,
        "inferred_od_mm": ingest.inferred_od_mm,
        "reference_od_mm": ingest.reference_od_mm,
        "deferred_reference": ingest.deferred_reference,
    }
    if recal:
        report["steps"]["ingest"].update({"recalibrated": recal})

    if subsample_stats:
        np.save(layout["processed"] / "subsampled_points.npy", step_input)
        report["steps"]["subsample"] = {"ok": True, **subsample_stats}

    np.save(layout["processed"] / "clean_points.npy", clean_points)
    write_json(layout["processed"] / "cleanup.json", to_dict(cleanup))
    report["steps"]["cleanup"] = {
        "ok": True,
        "input_points": cleanup.input_points,
        "output_points": cleanup.output_points,
        "removed_ratio": cleanup.removed_ratio,
        "suggested_radius_mm": cleanup.suggested_radius_mm,
    }

    np.save(layout["processed"] / "aligned_points.npy", aligned)
    write_json(layout["processed"] / "classification.json", to_dict(classification))
    report["steps"]["classify"] = {
        "ok": True,
        "family": classification.part_family,
        "confidence": classification.confidence,
        "method": classification.method,
        "axis": classification.axis,
        "axis_source": classification.axis_source,
        "pipe_diameter_mm": classification.pipe_diameter_mm,
        "pipe_length_mm": classification.pipe_length_mm,
    }
    if classification.detail.get("ml_fallback"):
        report["steps"]["classify"]["ml_fallback"] = classification.detail["ml_fallback"]
    if classification.detail.get("probabilities"):
        report["steps"]["classify"]["probabilities"] = classification.detail["probabilities"]
    if classification.part_family == "elbow":
        elbow_fields = {
            "bend_radius_mm",
            "tube_radius_mm",
            "arc_span_deg",
            "arc_start_deg",
            "coverage_fraction",
            "w_thickness_mm",
            "inplane_extent_mm",
            "recommended_mitre_segments",
            "torus_residual_rel",
        }
        for f in sorted(elbow_fields):
            if f in classification.detail:
                report["steps"]["classify"][f] = classification.detail[f]
        report["steps"]["classify"]["arc_length_mm"] = round(
            classification.pipe_length_mm, 4
        ) if classification.pipe_length_mm else None

    canonical = {
        "z_mm": profile.z_levels,
        "diameter_mm": profile.diameters,
        "slice_spacing_mm": profile.slice_spacing_mm,
        "slices": [
            {"z_mm": z, "diameter_mm": d}
            for z, d in zip(profile.z_levels, profile.diameters)
        ],
    }
    write_json(layout["processed"] / "canonical_profile.json", canonical)
    write_json(layout["processed"] / "profile.json", to_dict(profile))
    report["steps"]["profile"] = {
        "ok": True,
        "slices": profile.n_slices,
        "z_min_mm": profile.z_min_mm,
        "z_max_mm": profile.z_max_mm,
        "volume_mm3": profile.volume_mm3,
    }

    # QA gates
    if recal:
        final_scale = ingest.scale_factor * recal["scale_correction"]
        final_inferred_od = recal["od_after_mm"]
        final_reference_od = reference_od
    else:
        final_scale = ingest.scale_factor
        final_inferred_od = ingest.inferred_od_mm
        final_reference_od = ingest.reference_od_mm

    qa = run_qa(
        md,
        ingest_vertices=ingest.vertices,
        cleaned_points=cleanup.output_points,
        removed_ratio=cleanup.removed_ratio,
        inferred_od_mm=final_inferred_od,
        reference_od_mm=final_reference_od,
        scale_factor=final_scale,
        deferred_reference=ingest.deferred_reference,
        config=config,
    )
    write_json(layout["root"] / "qa_report.json", to_dict(qa))
    report["steps"]["qa"] = {"ok": True, "status": qa.status, "gates": qa.gates}
    report["qa_status"] = qa.status
    report["status"] = "done" if qa.status in ("pass", "warn") else "done_with_qa_fail"
    report["qa_summary"] = qa.summary
    return _finish(report, started)


def _finish(report: dict, started: float) -> dict:
    report["finished"] = time.time()
    report["duration_s"] = round(report["finished"] - started, 3)
    write_json(Path(report["job_root"]) / "phase1_report.json", report)
    return report


def _finish_failed(report: dict, failed_step: str, error: str, started: float) -> dict:
    report["status"] = "failed"
    report["failed_step"] = failed_step
    report["error"] = error
    report["steps"][failed_step] = {"ok": False, "error": error}
    return _finish(report, started)