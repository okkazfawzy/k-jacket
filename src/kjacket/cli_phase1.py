"""Phase 1 CLI: thin wrapper over :func:`kjacket.pipeline.run_phase1`.

Usage::

    python -m kjacket apply <scan> --metadata metadata.json [--job-root DIR] [--spacing 5]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Phase1Config
from .config2 import Phase2Config
from .io import find_scan_file, load_metadata
from .pipeline import run_phase1
from .pipeline2 import run_phase2, run_phase2_flatten, run_phase2_recon
from .step8_thermal import thermal_report
from .validation_pipework import FAMILIES, run_validation
from .__init__ import __version__


def _resolve_scan(args) -> str:
    if args.scan:
        return args.scan
    if args.scan_dir:
        found = find_scan_file(args.scan_dir)
        if found is None:
            sys.exit("no scan file found in scan dir")
        return str(found)
    sys.exit("provide a scan path or --scan-dir")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kjacket", description="K-JACKET Phase 1 pipeline")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    apply_p = sub.add_parser("apply", help="run full Phase 1 on a scan")
    apply_p.add_argument("scan", nargs="?", help="path to scan file")
    apply_p.add_argument("--scan-dir", help="directory to auto-discover the scan in")
    apply_p.add_argument("--metadata", required=True, help="path to metadata.json")
    apply_p.add_argument("--job-root", help="output job root (default: jobs/<job_id>)")
    apply_p.add_argument("--spacing", type=float, default=None, help="profile slice spacing mm")
    apply_p.add_argument("--voxel-size", type=float, default=None, help="pre-cleanup voxel downsampling mm")
    apply_p.add_argument("--min-points", type=int, default=None, help="QA clean-points floor")
    apply_p.add_argument("--ml-classifier", action="store_true",
                         help="use the learned PointNet classifier (needs torch + checkpoint; "
                              "falls back to the geometric heuristic on any failure)")
    apply_p.add_argument("--ml-model", help="ML checkpoint path (default: models/kjacket_vfs.pt)")
    apply_p.add_argument("--print", action="store_true", help="print JSON report to stdout")
    apply_p.add_argument("--json", help="optional config JSON file to override defaults")

    cad_p = sub.add_parser("cad", help="generate parametric jacket CAD (STEP/DXF) from a Phase 1 job")
    cad_p.add_argument("job_root", help="Phase 1 job root directory")
    cad_p.add_argument("--clearance", type=float, default=None, help="jacket clearance over measured OD (mm)")
    cad_p.add_argument("--thickness", type=float, default=None, help="jacket wall thickness (mm)")
    cad_p.add_argument("--axial-cover", type=float, default=None, help="axial cover beyond measured extent (mm)")
    cad_p.add_argument("--seam-allowance", type=float, default=None,
                       help="flatten seam allowance per panel edge (mm, default 20.0)")
    cad_p.add_argument("--operating-temp", type=float, default=None,
                       help="equipment operating temperature (C); enables thermal sizing")
    cad_p.add_argument("--target-surface", type=float, default=None, help="desired jacket outer surface temp (C)")
    cad_p.add_argument("--ambient", type=float, default=None, help="ambient temperature (C)")
    cad_p.add_argument("--material", help="preferred insulation material (elastomeric_foam, mineral_wool, ...)")
    cad_p.add_argument("--print", action="store_true", help="print JSON report to stdout")

    recon_p = sub.add_parser("recon", help="Poisson surface reconstruction (needs Open3D / .venv310)")
    recon_p.add_argument("job_root", help="Phase 1 job root directory")
    recon_p.add_argument("--depth", type=int, default=9, help="Poisson octree depth")
    recon_p.add_argument("--method", choices=["revolve", "poisson"], default="revolve",
                         help="reconstruction method (default: revolve)")
    recon_p.add_argument("--print", action="store_true", help="print JSON report to stdout")

    flat_p = sub.add_parser("flatten",
                            help="flatten an existing Phase 2 job jacket into 2D CNC panels (DXF)")
    flat_p.add_argument("job_root", help="job root directory (Phase 1 artifacts)")
    flat_p.add_argument("--seam-allowance", type=float, default=20.0,
                        help="seam allowance per panel edge (mm)")
    flat_p.add_argument("--clearance", type=float, default=None, help="jacket clearance over measured OD (mm)")
    flat_p.add_argument("--thickness", type=float, default=None, help="jacket wall thickness (mm)")
    flat_p.add_argument("--print", action="store_true", help="print JSON report to stdout")

    th_p = sub.add_parser("thermal",
                          help="deterministic insulation material + thickness sizing (design aid)")
    th_p.add_argument("od_mm", type=float, help="measured part/jacket outer diameter (mm)")
    th_p.add_argument("--operating-temp", type=float, required=True,
                      help="equipment operating temperature (C)")
    th_p.add_argument("--target-surface", type=float, default=65.0, help="target outer surface temp (C)")
    th_p.add_argument("--ambient", type=float, default=25.0, help="ambient temperature (C)")
    th_p.add_argument("--h", type=float, default=10.0, help="external convection coefficient (W/m2K)")
    th_p.add_argument("--material", default=None, help="preferred insulation material")
    th_p.add_argument("--min-thickness", type=float, default=25.0, help="minimum fabricatable thickness (mm)")
    th_p.add_argument("--clearance", type=float, default=10.0, help="jacket clearance over OD (mm)")

    val_p = sub.add_parser(
        "validate",
        help="validate the geometric classifier against the Pipework dataset",
    )
    val_p.add_argument("dataset_root", help="Pipework root dir (family subfolders of *.xyz)")
    val_p.add_argument("--per-family", type=int, default=20, help="scans per family (default 20)")
    val_p.add_argument("--family", action="append", default=None,
                       help="restrict to a Pipework folder (repeatable); default all mapped")
    val_p.add_argument("--seed", type=int, default=0, help="RNG seed for reproducible subset")
    val_p.add_argument("--print", action="store_true", help="print full JSON to stdout")

    args = ap.parse_args(argv)

    if args.command == "apply":
        scan = _resolve_scan(args)
        md = load_metadata(args.metadata)
        job_root = args.job_root or str(Path.cwd() / "jobs" / (md.job_id or Path(scan).stem))

        config = Phase1Config()
        if args.json:
            config = Phase1Config.from_dict(_read_config(args.json))
        if args.spacing is not None:
            config.slice_spacing_mm = args.spacing
        if args.voxel_size is not None:
            config.voxel_size_mm = args.voxel_size
        if args.min_points is not None:
            config.min_points = args.min_points
        if args.ml_classifier:
            config.use_ml_classifier = True
        if args.ml_model is not None:
            config.ml_model_path = args.ml_model

        report = run_phase1(scan, args.metadata, job_root, config)
        if args.print:
            print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"status={report['status']} qa={report.get('qa_status')} -> {report['job_root']}")
        return 0 if report["status"] != "failed" else 1

    if args.command == "cad":
        config = Phase2Config()
        if args.clearance is not None:
            config.clearance_mm = args.clearance
        if args.thickness is not None:
            config.thickness_mm = args.thickness
        if args.axial_cover is not None:
            config.axial_cover_mm = args.axial_cover

        thermal_kw: dict = {}
        if args.operating_temp is not None:
            thermal_kw["operating_temp_c"] = args.operating_temp
        if args.target_surface is not None:
            thermal_kw["target_surface_c"] = args.target_surface
        if args.ambient is not None:
            thermal_kw["ambient_c"] = args.ambient
        if args.material:
            thermal_kw["material"] = args.material

        report = run_phase2(args.job_root, config,
                            seam_allowance_mm=args.seam_allowance if args.seam_allowance is not None else 20.0,
                            thermal=thermal_kw or None)
        if args.print:
            print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        else:
            step_file = report.get("steps", {}).get("cad", {}).get("step_file")
            print(f"status={report['status']} -> {step_file}")
        return 0 if report["status"] != "failed" else 1

    if args.command == "recon":
        report = run_phase2_recon(args.job_root, depth=args.depth, method=args.method)
        if args.print:
            print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"status={report['status']} -> {report.get('steps', {}).get('recon', {}).get('mesh_file')}")
        return 0 if report["status"] != "failed" else 1

    if args.command == "flatten":
        config = Phase2Config()
        if args.clearance is not None:
            config.clearance_mm = args.clearance
        if args.thickness is not None:
            config.thickness_mm = args.thickness
        report = run_phase2_flatten(args.job_root, config, seam_allowance_mm=args.seam_allowance)
        if args.print:
            print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"status={report['status']} panels={report.get('steps', {}).get('flatten', {}).get('panels')} "
                  f"-> {report.get('steps', {}).get('flatten', {}).get('dxf_file')}")
        return 0 if report["status"] != "failed" else 1

    if args.command == "thermal":
        spec = thermal_report(
            args.operating_temp, args.od_mm,
            clearance_mm=args.clearance,
            target_surface_c=args.target_surface,
            ambient_c=args.ambient,
            h_w_m2k=args.h,
            min_thickness_mm=args.min_thickness,
            preferred_material=args.material,
        )
        print(json.dumps(spec, indent=2, ensure_ascii=False))
        return 0

    if args.command == "validate":
        summary = run_validation(
            args.dataset_root,
            families=args.family,
            per_family=args.per_family,
            seed=args.seed,
        )
        out = {
            "n": summary.n,
            "accuracy": summary.accuracy,
            "per_class": summary.per_class,
            "confusion": {"rows": FAMILIES, "matrix": summary.confusion},
            "skipped": summary.skipped,
        }
        if args.print:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"validate: acc={summary.accuracy:.2%} on {summary.n} scans "
                  f"(skipped={len(summary.skipped)})")
            for fam, d in summary.per_class.items():
                print(f"  {fam:<8} prec={d['precision']:.2%} recall={d['recall']:.2%} "
                      f"n={d['support']}")
        return 0

    return 1


def _read_config(path: str) -> dict:
    try:
        with Path(path).open("r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    except FileNotFoundError:
        sys.exit(f"config file not found: {path}")


if __name__ == "__main__":
    raise SystemExit(main())