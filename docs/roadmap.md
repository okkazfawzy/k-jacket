# K-JACKET Software Roadmap

## Product Goal
Offline-first industrial pipeline: on-site scan -> part recognition + canonical
profile -> zero-gap jacket -> SolidWorks-compatible STEP (AP214, ≤1 mm) ->
CNC-ready 2D DXF panels -> deterministic thermal sizing -> QA reports. Aligned
with the K-FLEX client SOW (software Phase 1, then an on-site edge device Phase 2).

## Current State (implemented)

Deterministic, offline point-cloud pipeline in `kjacket` (`src/kjacket/`), run via `python -m kjacket`:

- `apply <scan> --metadata meta.json` — Phase 1: ingest, scale calibration, cleanup, classification, radial profile, QA.
  - `step1_ingest.py` — raw load + reference-based scale calibration (mm).
  - `step2_cleanup.py` — SOR + ROR outlier removal.
  - `step3_classify.py` — geometric PCA/tube-likeness heuristic (valve/flange/sleeve) + Z-axis alignment.
  - `step3b_elbow.py` — **elbow/bend detection**: torus-sector fit over a swept bending-plane normal
    (40× PCA-eigenvector candidates + 3-direction direct test → refined local search), polar
    coarse→Nelder-Mead arc-centre fit, mean-centred Kasa circle-fit in `(rho, w)` space, then
    unwraps the bend to a straight cylinder so the downstream profile / jacket / flatten pipeline
    is unchanged. Gated by Rc/r, span, planarity and torus-RMS residuals; confidence mixes
    ratio/torus/planar/coverage scores. Detects 22.5°–180° (Rc/r 2.6–17.5); rejects straight
    pipes, flanges, valves. Runs as a pre-pass in the pipeline **before** PCA/ML (`config.enable_elbow`).
  - `step4_profile.py` — canonical profile `z_mm` / `diameter_mm`.
  - `step5_qa.py` — QA gates (min points, noise ratio, scale tolerance).
  - `validation_pipework.py` — `normalize_units` (metres -> mm) + validation harness.
  - **`ml_classify.py` + `--ml-classifier`** — learned PointNet (valve/flange/sleeve) as an *opt-in* replacement for the geometric heuristic; healthy fallback to geometry on any failure.
- `cad <job_root>` — Phase 2: parametric jacket section -> STEP (AP214) + section DXF + **flattened CNC panels (one exact rectangle per band)** + optional **thermal insulation sizing** (`--operating-temp ...`).
  - `step6_cad.py` — `build_jacket_section`, envelope-safe `decimate_section`, ring-compound STEP export.
  - `step7_flatten.py` — developable band -> rectangle, `jacket_flat_panels.dxf` + `flat_panels.json`.
  - `step8_thermal.py` — material catalogue + cylindrical steady-state thickness sizing (design aid).
- `recon <job_root> --method revolve|poisson` — reconstruction QA artifact (needs Open3D / `.venv310`).
- `validate <pipework_root>` — geometric classifier accuracy on the public Pipework dataset.
- `flatten <job_root>` / `thermal <od_mm> --operating-temp ...` — standalone step runners.

Job-root reports: `phase1_report.json`, `qa_report.json`, `phase2_report.json`,
`phase2_flatten_report.json`; artifacts: `processed/*.npy|json`, `artifacts/jacket.step`,
`jacket_section.dxf`, `jacket_flat_panels.dxf`, `flat_panels.json`, `thermal.json`, `recon_mesh.ply`.

## Scan formats (all work, tested)
`apply` loads **any** of: **PLY, OBJ, STL, GLB, GLTF, OFF, XYZ, PCD** (mesh or point cloud).
- Meshes/point clouds via `trimesh` (`step1_ingest.load_mesh`); GLB/GLTF scenes are
  flattened to their densest geometry.
- **PCD (ASCII + binary)** has a native loader (`_load_pcd`) because trimesh lacks a
  PCD reader; `binary_compressed` is the only unsupported PCD mode.
- `--scan-dir` auto-discovers `scan.<ext>` / `mesh.<ext>` / `point_cloud.<ext>`.
- Covered by `tests.test_phase1.TestSupportedFormats` (8 formats × ingest).

## Validation status
- Geometric baseline on Pipework: **58.05 %** (sleeve 86.7 / flange 56.6 / valve 42.2 recall) — `data/validation_report_geo_baseline.json`.
- **Learned PointNet (class-weighted, Z-aligned, 1024 pts): 97.02 % ± 1.52 %** over 5 object-level train/val splits — `models/kjacket_vfs.pt`, `data/validation_report_ml.json`. The 58 % geometric baseline justifies the learned classifier; the learned model is the production default when enabled.

## Environments
- **Python 3.13** (global `python`) — CAD export (CadQuery 2.8, ezdxf, trimesh, scipy, numpy). torch 2.7.1+cu128 also present.
- **Python 3.10 (`\.venv310`)** — torch 2.13.0+cu126 + Open3D 0.19; run `apply --ml-classifier` and `recon` here.

## MVP Scope
- Families: valves, flanges, sleeves, **elbows/bends**. Outputs: STEP + DXF + flat panels + thermal + QA. Deployment: offline desktop first, on-prem later.

## Phase Plan (one phase fully finished before the next — per client review)

### Phase A — Integrated CLI pipeline (DONE)
Steps 1-8 of the SOW wired into `apply`/`cad`/`recon`/`flatten`/`thermal`/`validate`:
ingest -> calibrate -> classify (**ML-first** with geometric fallback) -> profile ->
STEP + DXF + flat panels + thermal spec -> QA. 35 unit tests green.
**DoD met:** a single command chain produces all deliverables; ML + flatten + thermal wired; docs updated.
- **Elbow/bend support added (Phase A.1):** `step3b_elbow` torus-sector fit with polar unwrap to a
  straight cylinder; wired as a pre-pass in `_classify_points` before PCA/ML. Verified on synthetic
  22.5°/30°/45°/60°/90°/180° bends at Rc = 150/400/1000 mm (Rc error ≤ 3 mm) and correct rejection
  of straight/flange/valve clouds. On-site tailpipe + bend calibration data still pending.

### Phase B — ≤1 mm accuracy + gap verification
- ✅ **Accuracy measured (T2.1/T2.2):** synthetic calibration set built (`data/synth_calib`,
  `tools/make_calib_set.py`) and benchmarked (`tools/bench_calib_accuracy.py`):
  **OD RMS = 0.62 mm, jacket RMS deviation = 0.31 mm** on 9 cases — both under the
  ≤1 mm target. Root-cause fix: `step4_profile` switched from ConvexHull (noise-bristle
  OD bias +1..4 mm) to family-aware radial estimators (shell median [5,95] %; rim median
  [98,100] % for flange/valve).
- ✅ **Gap QA report emitted (T2.3, `step6b_gap`):** `run_phase2` writes
  `artifacts/gap_report.json` + `report["steps"]["gap"]` with NORSOK M-004 standard
  (<1.5 mm) and K-JACKET target (≤1 mm), gated per job.
- ✅ **Elbow end-to-end verified:** 86 % recall on real Pipework (Elbow 90 95 %,
  Elbow non-90 78 %); full Phase 2 (STEP + DXF + flatten + thermal + gap) test-green
  on an elbow scan.
- Remaining: STEP import check in SolidWorks (or validated STEP parser) — pythonocc-core (T0.2).

### Phase B2 — Real 3D modeling, unit by unit (وحدة وحدة) + material/thermal delivery
- ✅ **Curved elbow module (B2.1, `step6c_cad3d`):** the true curved elbow jacket is
  now a **torus-sector shell** (`artifacts/jacket_3d.step`) replacing the straight
  unrolled body. Built from `MakeTorus(Rc,ro)` − `MakeTorus(Rc,ri)` (one exact
  boolean) + two planar half-space trims — primitive-safe on the Py3.13 OCC build.
  Volume verified exact (deviation 0.0; span-parametric trim). Flat panels/DXF
  unchanged (developable). Wired as `report["steps"]["cad3d"]`.
- ✅ **Material/thickness/thermal merge (B2.2, `step6d_bom`):** every job now emits
  `artifacts/bom.json` (schema v1: family/geometry, dimensions, material, sheet
  thickness, clearance, OD, area, volume, thermal spec, deliverables) and the
  STEP bodies carry a product name embedding that identity
  (`KJ-ELBOW-OD114.3-S92-R400-MINERALWOOL`).
- ✅ **Reducer module (B2.3, `step3c_reducer` + `step6c_cad3d`):** a cone/reducer
  detector (taper-band fit `detect_reducer`) + `ReducerJacketParams` +
  `_cone_shell_shape` made from `MakeCone(ro1,ro2)` − `MakeCone(ri1,ri2)` (one
  `BRepAlgoAPI_Cut`, no revolve) — the 3D jacket is a true truncated-cone shell
  with `volume_deviation_frac ≈ 0`. BOM product
  `KJ-REDUCER-OD166.1-OUT115.2-MINERALWOOL` (OD + OUT suffix). Elbow pre-pass
  gained a constant-cross-section gate so cones are not swallowed as bends, and
  ingest defers the cylinder-model reference calibration on tapered/curved
  bodies (family-aware recalibration re-applies it on the unrolled geometry).
  Demo job: `jobs/3d_reducer_demo`.
- Up next: tee (branch cylinder union/compound) and sleeve-cap 3D modules (B2.3),
  then unified deliverable surface across all families (B2.4).

### Phase C — Real on-site + caliper validation
- Real K-FLEX scan(s) + manual caliper measurements; tune scale calibration and clearance.
- Calibration target/bar workflow for the field.

### Phase D — Reporting + local review
- PDF technical sheets / shop drawings; local 4-view or exploded preview viewer.

### Phase E — Edge device (client SOW Phase 2)
- Dedicated portable scanner (blue structured light) + on-board processing; needs hardware decisions.

## Later / parked
- On-prem server deployment and optional cloud sync (non-sensitive artifacts only).
- Additional Pipework families (Tees, Reducers, etc.) and industrial datasets (DeepPipes / Industrial3D).
- STEP gap-feature verification automation against NORSOK criteria.