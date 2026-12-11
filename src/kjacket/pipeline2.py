"""Phase 2 pipeline orchestrator — parametric CAD from Phase 1 artifacts.

Consumes ``processed/canonical_profile.json`` + ``processed/classification.json``
and emits ``artifacts/{jacket.step, jacket_section.dxf, jacket.json}`` plus a
consolidated ``phase2_report.json`` in the job root.
"""

from __future__ import annotations

import time
from pathlib import Path

from .config2 import Phase2Config
from .io import ensure_job_layout, write_json
from .step6_cad import (
    build_jacket_section,
    export_dxf,
    export_step,
    jacket_report,
)
from .step7_flatten import export_flat_panels_dxf, flatten_report, flatten_section
from .step8_thermal import thermal_report
from .step6b_gap import gap_report
from .step6c_cad3d import (
    Cad3DError,
    ElbowJacketParams,
    ReducerJacketParams,
    elbow_3d_available,
    export_elbow_jacket,
    export_reducer_jacket,
    reducer_3d_available,
)
from .step6d_bom import BomParts, build_bom, step_product_name


def _load_json(path: Path) -> dict:
    import json
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_phase2(job_root: str, config: Phase2Config | None = None,
               seam_allowance_mm: float = 20.0,
               thermal: dict | None = None) -> dict:
    config = config or Phase2Config()
    started = time.time()
    layout = ensure_job_layout(job_root)
    report: dict = {
        "job_root": str(layout["root"]),
        "config": config.as_dict(),
        "started": started,
        "status": "running",
        "steps": {},
    }

    profile_path = layout["processed"] / "canonical_profile.json"
    classification_path = layout["processed"] / "classification.json"
    if not profile_path.exists() or not classification_path.exists():
        return _fail(report, started,
                     f"missing Phase 1 artifacts in {layout['processed']} "
                     "(run `python -m kjacket apply` first)")

    profile = _load_json(profile_path)
    classification = _load_json(classification_path)
    report["steps"]["input"] = {
        "ok": True,
        "family": classification.get("part_family"),
        "slices": len(profile.get("diameter_mm", [])),
        "z_range_mm": [profile.get("z_mm", [None, None])[0],
                       profile.get("z_mm", [None, None])[-1]],
    }

    try:
        section = build_jacket_section(profile, config)
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        return _fail(report, started, f"section build failed: {exc}")

    artifacts = layout["artifacts"]

    # ---- thermal insulation sizing (optional, requires operating_temp) ----
    # Computed first so the STEP product name can carry the insulation material
    # (B2.2 material/thickness/thermal merge).
    thermal_step: dict | None = None
    if thermal:
        try:
            od = float(max(profile.get("diameter_mm", [0.0])))
            if od <= 0:
                raise ValueError("part OD unknown; cannot size insulation")
            spec = thermal_report(
                thermal["operating_temp_c"], od,
                clearance_mm=config.clearance_mm,
                target_surface_c=thermal.get("target_surface_c", 65.0),
                ambient_c=thermal.get("ambient_c", 25.0),
                h_w_m2k=thermal.get("h_w_m2k", 10.0),
                min_thickness_mm=thermal.get("min_thickness_mm", 25.0),
                preferred_material=thermal.get("material"),
            )
            write_json(artifacts / "thermal.json", spec)
            report["steps"]["thermal"] = {"ok": True, **spec}
            thermal_step = spec
        except Exception as exc:  # noqa: BLE001 - surfaced into report
            report["steps"]["thermal"] = {"ok": False, "error": str(exc)}

    material = (thermal_step or {}).get("material") or "unspecified"
    product_name = step_product_name({**classification,
                                      **(classification.get("detail") or {})}, material)

    step_result: dict = {"ok": True, "step_file": "", "step_bytes": 0,
                         "dxf_file": "", "dxf_bytes": 0}
    try:
        step_path = export_step(section, artifacts / "jacket.step", product_name)
        step_result["step_file"] = str(step_path)
        step_result["step_bytes"] = step_path.stat().st_size
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        step_result = {"ok": False, "error": str(exc)}
    try:
        dxf_path = export_dxf(section, artifacts / "jacket_section.dxf")
        step_result["dxf_file"] = str(dxf_path)
        step_result["dxf_bytes"] = dxf_path.stat().st_size
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        step_result = {"ok": step_result.get("ok", True) and False, "dxf_error": str(exc)}

    if step_result.get("ok"):
        write_json(artifacts / "jacket.json", section.as_dict())

    report["steps"]["cad"] = step_result
    summary = jacket_report(section, classification, profile, config)
    report["steps"]["jacket"] = {"ok": True, **summary}

    # ---- true 3D body for the real (curved/tapered) part, module by module ----
    # Elbow: torus-sector shell; reducer: conical shell — both exact-verified
    # volumes. The straight `jacket.step` above stays for the flat/DXF cutting
    # profiles (both families are developable, so panels are unchanged).
    cad3d: dict = {"ok": False, "family": classification.get("part_family")}
    family = classification.get("part_family")
    detail = classification.get("detail") or {}
    if family == "elbow" and elbow_3d_available(detail):
        try:
            params = ElbowJacketParams.from_classification(detail, config)
            cad3d = {"ok": True, "family": "elbow",
                     **export_elbow_jacket(params, artifacts / "jacket_3d.step",
                                           product_name)}
        except (Cad3DError, OSError, ValueError) as exc:  # noqa: BLE001 - surfaced
            cad3d = {"ok": False, "family": "elbow", "error": str(exc)}
    elif family == "reducer" and reducer_3d_available(detail):
        try:
            params = ReducerJacketParams.from_classification(detail, config)
            cad3d = {"ok": True, "family": "reducer",
                     **export_reducer_jacket(params, artifacts / "jacket_3d.step",
                                             product_name)}
        except (Cad3DError, OSError, ValueError) as exc:  # noqa: BLE001 - surfaced
            cad3d = {"ok": False, "family": "reducer", "error": str(exc)}
    elif family in ("elbow", "reducer"):
        cad3d["note"] = f"{family} 3D params missing; straight jacket only"
    report["steps"]["cad3d"] = cad3d

    # ---- gap QA (NORSOK M-004 / JIP33 style) vs the nominal part OD ----
    gap = gap_report(profile, job_root)
    try:
        from .io import write_json as _write_json

        _write_json(artifacts / "gap_report.json", gap)
    except Exception:  # noqa: BLE001 - gap report is optional QA, never fatal
        pass
    report["steps"]["gap"] = {"ok": True, **gap}

    # ---- flat-panel flatten (one exact rectangle per axial band, DXF) ----
    try:
        panels = flatten_section(section, seam_allowance_mm=seam_allowance_mm)
        flat_dxf = export_flat_panels_dxf(panels, artifacts / "jacket_flat_panels.dxf")
        flat_report = flatten_report(section, panels, seam_allowance_mm, flat_dxf)
        write_json(artifacts / "flat_panels.json", flat_report)
        report["steps"]["flatten"] = {"ok": True, **flat_report}
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        report["steps"]["flatten"] = {"ok": False, "error": str(exc)}

    # ---- BOM (material / thickness / thermal / dims / deliverables) ----
    try:
        bom = build_bom(BomParts(
            classification=classification,
            profile=profile,
            jacket=summary,
            section=section,
            config=config,
            cad3d=cad3d,
            thermal=thermal_step,
            deliverables={
                "step": str(artifacts / "jacket.step"),
                "jacket_3d_step": str(artifacts / "jacket_3d.step") if cad3d.get("ok") else None,
                "section_dxf": str(artifacts / "jacket_section.dxf"),
                "flat_panels_dxf": str(artifacts / "jacket_flat_panels.dxf"),
                "thermal": str(artifacts / "thermal.json") if thermal_step else None,
                "gap_report": str(artifacts / "gap_report.json"),
            },
            job_root=str(layout["root"]),
        ))
        write_json(artifacts / "bom.json", bom)
        report["steps"]["bom"] = {"ok": True,
                                  "product_name": bom["product"]["name"],
                                  "material": bom["jacket"]["material"],
                                  "sheet_thickness_mm": bom["jacket"]["sheet_thickness_mm"]}
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        report["steps"]["bom"] = {"ok": False, "error": str(exc)}

    report["status"] = "done" if step_result.get("ok") else "done_incomplete"
    report["finished"] = time.time()
    report["duration_s"] = round(report["finished"] - started, 3)
    write_json(layout["root"] / "phase2_report.json", report)
    return report


def run_phase2_flatten(job_root: str, config: Phase2Config | None = None,
                       seam_allowance_mm: float = 20.0) -> dict:
    """Standalone flatten: re-build the jacket section from a Phase 1 job and
    emit the CNC flat panels (``artifacts/jacket_flat_panels.dxf``)."""
    config = config or Phase2Config()
    started = time.time()
    layout = ensure_job_layout(job_root)
    report: dict = {"job_root": str(layout["root"]), "config": config.as_dict(),
                    "started": started, "status": "running", "steps": {}}

    profile_path = layout["processed"] / "canonical_profile.json"
    if not profile_path.exists():
        return _fail(report, started, f"missing canonical_profile.json in {layout['processed']}")
    profile = _load_json(profile_path)
    try:
        section = build_jacket_section(profile, config)
        panels = flatten_section(section, seam_allowance_mm=seam_allowance_mm)
        out = export_flat_panels_dxf(panels, layout["artifacts"] / "jacket_flat_panels.dxf")
        fr = flatten_report(section, panels, seam_allowance_mm, out)
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        return _fail(report, started, f"flatten failed: {exc}")

    write_json(layout["artifacts"] / "flat_panels.json", fr)
    report["steps"]["flatten"] = {"ok": True, **fr}
    report["status"] = "done"
    report["finished"] = time.time()
    report["duration_s"] = round(report["finished"] - started, 3)
    write_json(layout["root"] / "phase2_flatten_report.json", report)
    return report


def _fail(report: dict, started: float, error: str) -> dict:
    report["status"] = "failed"
    report["steps"]["errors"] = report.setdefault("steps", {}).get("errors", []) + [error]
    report["error"] = error
    report["finished"] = time.time()
    report["duration_s"] = round(report["finished"] - started, 3)
    write_json(Path(report["job_root"]) / "phase2_report.json", report)
    return report


def run_phase2_recon(job_root: str, depth: int = 9, method: str = "revolve") -> dict:
    """Surface-reconstruct the cleaned cloud (requires Open3D / .venv310).

    ``method``:
      - "revolve" (default): B-spline radial-profile revolve -> clean shell mesh
        with sub-mm shell deviation, no Poisson interior fill.
      - "poisson": classic Poisson volume reconstruction (validation fallback).
    """
    import numpy as np

    from .step5b_reconstruct import (
        poisson_mesh, radial_deviation, revolved_mesh, shell_deviation,
        write_mesh_ply,
    )

    started = time.time()
    layout = ensure_job_layout(job_root)
    report: dict = {"job_root": str(layout["root"]), "started": started,
                    "status": "running", "steps": {}, "method": method}

    clean_path = layout["processed"] / "clean_points.npy"
    profile_path = layout["processed"] / "canonical_profile.json"
    if not clean_path.exists() or not profile_path.exists():
        return _fail(report, started, f"missing Phase 1 artifacts in {layout['processed']}")

    points = np.load(str(clean_path))
    try:
        if method == "poisson":
            mesh, stats = poisson_mesh(points, depth=depth)
        else:
            mesh, stats = revolved_mesh(points)
    except Exception as exc:  # noqa: BLE001 - surfaced into report
        return _fail(report, started, f"reconstruction failed: {exc}")

    ply = write_mesh_ply(mesh, layout["artifacts"] / "recon_mesh.ply")
    profile = _load_json(profile_path)
    deviation = radial_deviation(mesh, profile)
    shell = shell_deviation(mesh, points)
    report["steps"]["recon"] = {"ok": True, "mesh_file": str(ply),
                                "ply_bytes": ply.stat().st_size, **stats}
    report["steps"]["deviation"] = {"ok": True, **deviation}
    report["steps"]["shell_deviation"] = {"ok": True, **shell}
    report["status"] = "done"
    report["finished"] = time.time()
    report["duration_s"] = round(report["finished"] - started, 3)
    write_json(layout["root"] / "phase2_report.json", report)
    return report