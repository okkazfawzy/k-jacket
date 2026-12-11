# K-JACKET - Technical Reference (A-Z)

Complete developer reference for the K-JACKET project (`E:\poc`). Written so a
new engineer can pick it up and start working immediately.

---

## 0. What this project does

Offline pipeline: **3D scan -> point cloud -> part classification -> canonical
profile -> zero-gap insulation jacket -> STEP AP214 (SolidWorks, <= 1 mm) -> DXF
CNC panels -> thermal sizing -> QC report.**

Covers valve / flange / sleeve / **elbow (bend)** families today; the goal is
all 17 industrial fitting families. Fully offline, deterministic, python-only
core (numpy + scipy; torch optional for ML; Open3D only for recon).

---

## 1. Repository layout

```
E:\poc\
- src\kjacket\                # the package (import as `kjacket`)
  - __init__.py               # package version
  - __main__.py               # `python -m kjacket` entry -> cli_phase1.main
  - cli_phase1.py             # ALL CLI subcommands (apply/cad/recon/flatten/thermal/validate)
  - config.py                 # Phase1Config  (every Phase-1 threshold, single source of truth)
  - config2.py                # Phase2Config  (CAD clearance/thickness/cover/decimate)
  - models.py                 # dataclasses: metadata and result contracts
  - io.py                     # JSON helpers, metadata loader, scan discovery, job layout
  - pipeline.py               # Phase 1 orchestrator (run_phase1)
  - pipeline2.py              # Phase 2 orchestrator (run_phase2 / _flatten / _recon)
  - step0_subsample.py        # edge-preserving voxel downsampling
  - step1_ingest.py           # load + scale calibration (mm)
  - step2_cleanup.py          # SOR + ROR outlier removal
  - step3_classify.py         # geometric PCA / tube-likeness classifier
  - step3b_elbow.py           # torus elbow detector + unwrap (pre-pass)
  - step3c_reducer.py         # cone/reducer detector (taper band fit)
  - step4_profile.py          # canonical z<->diameter profile
  - step5_qa.py               # QA acceptance gates
  - step5b_reconstruct.py     # Poisson / revolve surface recon (Open3D)
  - step6_cad.py              # STEP (AP214) + DXF + jacket section (CadQuery/ezdxf)
  - step7_flatten.py          # 2D CNC flat panels (DXF)
  - step8_thermal.py          # insulation material + thickness sizing
  - ml_classify.py            # PointNet classifier (torch)
  - validation_pipework.py    # validate harness on the Pipework dataset
- tests\
  - test_phase1.py            # 36 tests: ingest->elbow->classify->profile->QA->formats
  - test_phase2.py            # jacket section / CAD export / flatten / thermal
- tools\
  - bench_elbow_pipework.py   # elbow detector benchmark vs real Pipework
- docs\
  - roadmap.md                # phases A-E + status
  - TASK_PLAN.md              # all tasks T0.1-T5.1
  - TIER2_RESEARCH.md         # datasets / accuracy anchors / STEP-vs-SolidWorks
  - dependencies.md
- README.md                   # user-facing README (Arabic + English)
- data\
  - datasets\pipework\        # 7 families (valve/flange/sleeve) - ML training source
  - datasets\pipework_full\   # 17 families / 4,644 xyz (T0.1 done) - full Pipework
  - synthetic\                # flange_test, sleeve_test (synthetic scans)
  - input\                    # experimental scans (chair.png ...)
- models\kjacket_vfs.pt       # PointNet checkpoint (97.02 %)
- artifacts\                  # experiment outputs (benchmarks, STEP samples)
- jobs\<job_id>\              # per-scan job roots (see section 5)
```

---

## 2. Environments & dependencies

| Env | Python | Purpose |
|---|---|---|
| **global `python`** | 3.13.5 | Main runtime. Has cadquery 2.8, ezdxf, trimesh 4.x, scipy, numpy, torch 2.7.1+cu128, gdown. |
| **`.venv310`** | 3.10.11 | torch 2.13.0+cu126 + **Open3D** 0.19. No CadQuery. Used for `apply --ml-classifier` and `recon`. |

Rules of thumb:
- `python -m kjacket apply|cad|flatten|thermal|validate` -> **global**.
- `recon` requires Open3D -> use **.venv310**.
- `apply --ml-classifier` works in either (torch present in both).
- Tests run in global: `python -m pytest tests -q` -> **54 collected, 52 passed,
  2 skipped** (the 2 skips are the Open3D poisson/recon tests).

Core deps (global): `numpy scipy trimesh cadquery ezdxf torch pillow gdown`.
Open3D settles only in .venv310. No other heavy deps needed for Phase 1/2.

---

## 3. CLI reference (`python -m kjacket <command>`)

All subcommands are defined in `src/kjacket/cli_phase1.py`. Pass `--print` to
dump the full JSON report instead of the one-line summary.

### 3.1 `apply` - full Phase 1
```powershell
python -m kjacket apply <scan> --metadata <meta.json> [options]
```
- `scan` - any supported scan file (see 7.1).
- `--scan-dir <dir>` - auto-discover `scan.*/mesh.*/point_cloud.*`.
- `--metadata <json>` (required) - see 6.1.
- `--job-root <dir>` - output root (default `jobs/<job_id>`).
- `--spacing <mm>` - profile slice spacing (default 5.0).
- `--voxel-size <mm>` - pre-cleanup voxel downsampling.
- `--min-points <n>` - QA cleaned-points floor (default 50 000).
- `--ml-classifier` - use the PointNet classifier (falls back to geometry on error).
- `--ml-model <path>` - ML checkpoint (default `models/kjacket_vfs.pt`).
- `--json <config.json>` - override Phase-1 defaults from a JSON file.

Exit code: `0` unless the pipeline **failed**; `done_with_qa_fail` still exits 0.

### 3.2 `cad` - Phase 2 parametric jacket -> STEP/DXF
```powershell
python -m kjacket cad <job_root> [--clearance 10.0] [--thickness 2.0]
                         [--axial-cover 0.0] [--seam-allowance 20.0]
                         [--operating-temp <C>] [--target-surface <C>]
                         [--ambient <C>] [--material <name>] [--print]
```
- Requires Phase-1 artifacts in `<job_root>/processed/` (`canonical_profile.json`
  + `classification.json`).
- `--operating-temp` implies thermal sizing; without it the thermal step is skipped.

### 3.3 `recon` - surface reconstruction QA artifact
```powershell
python -m kjacket recon <job_root> [--depth 9] [--method revolve|poisson]
```
- `revolve` (default): B-spline radial profile revolve -> clean shell,
  sub-mm shell deviation.
- `poisson`: classic Poisson volume recon. Needs `.venv310` (Open3D).

### 3.4 `flatten` - standalone CNC panel generation
```powershell
python -m kjacket flatten <job_root> [--seam-allowance 20.0]
                            [--clearance <mm>] [--thickness <mm>] [--print]
```
Rebuilds the jacket section from the profile and emits
`artifacts/jacket_flat_panels.dxf`.

### 3.5 `thermal` - standalone insulation sizing
```powershell
python -m kjacket thermal <od_mm> --operating-temp <C>
                        [--target-surface 65.0] [--ambient 25.0] [--h 10.0]
                        [--material <name>] [--min-thickness 25.0] [--clearance 10.0]
```

### 3.6 `validate` - geometric classifier vs Pipework
```powershell
python -m kjacket validate <dataset_root> [--per-family 20] [--family <dir>]...
                                           [--seed 0] [--print]
```
Prints per-family precision/recall + overall accuracy on the public Pipework data
(uses the geometric heuristic with `hint="unknown"`).

### 3.7 `--version`
`python -m kjacket --version` prints the package version.

---

## 4. What each step module does (function-level)

### 4.1 `step0_subsample.py`
- `voxel_downsample(points, voxel_size_mm, curvature_k=16,
  keep_curvature_quantile=0.90, config=None) -> (points, stats)` -
  edge-preserving: grid-decimates flat regions but keeps high-curvature (edge)
  points so small features (flange rims, bolt holes) survive.
- `_surface_variation(points, k)`, `_grid_sample(points, voxel_size)` - internals.

### 4.2 `step1_ingest.py`
- `ingest_scan(scan_path, metadata) -> (scaled_points, IngestResult)`
  Loads mesh or point cloud via `trimesh` (`load_mesh`); native PCD reader
  (`_load_pcd`) for ASCII + binary (not `binary_compressed`); GLB/GLTF scenes
  flattened to densest geometry. Computes a **global mm scale factor**:
  `compute_scale_factor(points, metadata)` - if `depth_unit_scale` given use it;
  else if `expected_pipe_outer_diameter_mm` given, solve scale so the pipe-like
  horizontal diameter matches (with fallbacks and warnings); else 1.0.
  Throws `IngestError` on unsupported/unparseable input.
- **Taper/curvature gate**: `_axial_radius_spread(points)` (end-vs-mid radial
  median ratio; 0 for cylinder/flange/elbow, >`_RADIAL_SPREAD_MAX`=0.12 for a
  monotonic taper). When a reference exists but the body is tapered/curved the
  cylinder-model fit is **deferred** (`deferred_reference=True`,
  `reference_od_mm` kept, `inferred_od_mm` stays None) and the units stay
  mm-normalised; the family-aware recalibration re-applies the reference on the
  unrolled geometry where the fit is exact (elbow/reducer).
- `IngestResult`: source_path, vertices, has_color, extents_mm, bounds_mm,
  scale_factor, reference_od_mm, inferred_od_mm, deferred_reference, warnings.

### 4.3 `step2_cleanup.py`
- `cleanup_cloud(points, config=None, radius_mm=None) -> (clean, CleanupResult)`
  Statistical Outlier Removal (SOR: k-NN distances, `sor_alpha` x sigma) then
  Radius Outlier Removal (ROR). Radius auto-adapted from NN statistics when
  `radius_mm` is None. Reports removed_ratio + suggested_radius_mm.

### 4.4 `step3_classify.py` - geometric classifier
- `classify_cloud(points, hint, config=None) -> (ClassificationResult, aligned_points)`
  PCA eigen-decay + tube-likeness heuristic; maps `hint` (metadata) and geometry
  to **valve / flange / sleeve** (or `unknown`); returns an axis candidate (with
  `axis_source`), estimated `pipe_diameter_mm`, `pipe_length_mm`, confidence, detail.
- Helpers: `_pca_eigensystem`, `_rotate_to_z`, `align_to_z`, `_radial_dispersion`,
  `_axis_candidate_score`, `choose_axis`, `_tube_likeness`.

### 4.5 `step3b_elbow.py` - elbow / bend detector (the key recent module)
- `detect_elbow(points, config=None) -> ElbowResult | None`
  Full algorithm: `_best_bend_plane` -> `_fit_arc_centre` -> `_torus_circle_fit`
  -> gates:
  1. **`_best_bend_plane`** - picks the bending-plane normal `n` by sweeping 40
     candidate normals in the PCA degenerate subspace + direct test of the 3
     eigenvectors, scored by torus-collapse quality, refined over the top-4.
  2. **`_fit_arc_centre`** - polar coarse grid (radii 0..6x extent, 24 angles) +
     Nelder-Mead refine on the `(rho, w)`-collapse objective; the centre often
     lies OUTSIDE the cloud bbox (short bends).
  3. **`_torus_circle_fit`** - mean-centred Kasa circle fit in `(rho, w)` space
     -> `(Rc, zc, r)`. Kasa on mean-centred coords avoids the near-singular
     design matrix that otherwise inflates `r`.
- **Gates**: points >= 200; `1.45 <= Rc/r <= 30`; band fraction >= 0.4 within
  `1.5r`; arc span `10..300 deg`; planarity `w_thickness/(2r) <= 1.25`;
  torus-RMS / `r < 0.10`; confidence >= `elbow_min_confidence` (0.5).
- **Constant-cross-section gate** (`_TUBE_RADIUS_REL_VAR = 0.05`): after the band
  fit, `rt = sqrt((rho[band]-Rc)^2 + (w[band]-zc)^2)`; when
  `std(rt)/mean(rt) > 0.05` the candidate is rejected — a bend keeps a constant
  tube radius along the arc while a cone/reducer tapers, so reducers are never
  swallowed by the elbow pre-pass (measured: bare confidence 0.57 would fire on a
  reducer cone before this gate).
- **Confidence** = `0.30*ratio_score + 0.30*torus_score + 0.20*planar_score
  + 0.20*coverage`.
- `ElbowResult` fields: plane_normal, u_axis/v_axis (in-plane), center=(cx,cy),
  centerline_radius_mm (Rc), tube_radius_mm (r), theta0, theta_span_rad,
  coverage, w_thickness, inplane_extent, confidence, detail (bend_radius_mm,
  tube_radius_mm, arc_span_deg, arc_start_deg, coverage_fraction, w_thickness_mm,
  inplane_extent_mm, recommended_mitre_segments, torus_residual_rel, method).
- `od_mm` property = `2*r`; `arc_length_mm` property = `Rc * theta_span`.
- `unroll_elbow(points, elbow) -> (N,3)` - maps bend -> straight cylinder coords
  `[rho - Rc, w, Rc*theta]` (axis Z); downstream profile/jacket pipeline unchanged.
- `elbow_axis(elbow)` - tangent direction of the arc at bend start (unit, world frame).
- `try_classify_elbow(points, hint, config) -> (ClassificationResult, unrolled) | None`
  - honors `config.enable_elbow`; builds
  `ClassificationResult(part_family="elbow", method="elbow-torus",
  axis_source="elbow-arc", pipe_diameter_mm=2r, pipe_length_mm=arc_length)`.

### 4.5b `step3c_reducer.py` - cone / reducer detector
- `detect_reducer(points, config) -> dict | None` — envelope-diameter slices
  (family sleeve estimator), smoothed with a 3-window mean using
  `np.convolve(..., mode="valid")` (mode="same" zero-pads the edges and fakes
  radius dips on the first/last slices that corrupt the end-flatness test).
  Gates:
  - ratio `od_inlet0/od_outlet0 >= _RATIO_MIN (1.10)`, sign-dominance
    `>= _SIGN_DOM_MIN (0.85)`, ramp linearity `R^2 >= _RAMP_R2_MIN (0.75)`,
    ramp span fraction `>= _RAMP_FRAC_MIN (0.20)` and length
    `>= _RAMP_LEN_MIN_MM (60.0)`.
  - taper band = smoothed radii strictly inside the two end radii (5% margin) so
    flat entry/exit stubs drop out of the ramp extent and the linearity measure.
  - **End ODs**: when the extreme-slice radii are a flat stub (`std <=
    _END_FLAT_STD_MM = 0.30`) use the plateau median; otherwise extrapolate the
    taper line to the axial 1%/99% percentiles (corrects the cone-tip bias where
    no plateau exists). inlet = the LARGE end (value-based, orientation-free).
- Output detail: `od_inlet_mm`, `od_outlet_mm`, `reducer_length_mm`,
  `cone_half_angle_deg`, `cone_slope_mm_per_mm`, `ramp_span_frac`, `profile_r2`,
  `dominant_sign_fraction`, `confidence`, `method="cone-taper"`.
- `try_classify_reducer(points, config) -> ClassificationResult | None` — wraps
  detect + builds `ClassificationResult(part_family="reducer", ...)`; wired into
  `pipeline._classify_points` only when the base family is in
  (`sleeve`, `valve`, `unknown`) and `config.enable_reducer`; `_recorrection_factor`
  measures `detail.od_inlet_mm` for family "reducer".
- Hint mapping in `step3_classify.py`: `reducer/conical/pipe reducer/cone` -> base
  family `sleeve` (low-confidence), letting the reducer detector refine it.

### 4.6 `step4_profile.py`
- `build_profile(aligned_points, config) -> ProfileResult`
  Slices the aligned cloud along Z every `slice_spacing_mm`; per-slice diameter
  = robust radial spread (median/percentile-based, min-points-guarded). Output
  `z_levels`, `diameters`, bbox, `volume_mm3` (revolved-volume estimate).
  Helpers `_slice_diameters`, `_revolved_volume`.

### 4.7 `step5_qa.py`
- `run_qa(metadata, ingest_vertices, cleaned_points, removed_ratio, inferred_od_mm,
  reference_od_mm, scale_factor, deferred_reference=False, config) -> QaReport`
  Gates (each -> pass/warn/fail): **min clean points** (50 000), **noise ratio**
  (`removed_ratio <= 0.45`), **scale tolerance** (measured/reference OD within
  +-5 % if a reference is provided). When `deferred_reference` is set the scale
  gate passes as `reference_deferred_to_recalibration` (the reference is
  re-applied by the family-aware recalibration on the unrolled geometry).

### 4.8 `step5b_reconstruct.py` (needs Open3D)
- `poisson_mesh(points, depth=9, radius=None, ...) -> (mesh, stats)` - normal
  estimation + Poisson.
- `revolved_mesh(points, axial_steps=256, angular_steps=128, ...) -> (mesh, stats)`
  - B-spline radial profile revolve.
- `shell_deviation(mesh, points)` / `radial_deviation(mesh, profile)` - mm
  deviations vs the cloud/profile.
- `write_mesh_ply(mesh, out_path)` - writes `recon_mesh.ply`.

### 4.9 `step6_cad.py` - STEP / DXF export
- `build_jacket_section(profile, config=None) -> JacketSection` - maps
  `(z_mm, diameter_mm)` -> inner `OD/2 + clearance`, outer `inner + thickness`;
  optional axial cover; optional `decimate_section`.
- `decimate_section(section, tolerance_mm)` - envelope-safe merge: grouped slices
  emit at group **max** radius (never dips below measured points) -> zero-gap
  guarantee.
- `export_step(section, path)` - CadQuery revolve -> **STEP AP214** (`jacket.step`).
- `export_dxf(section, path)` - ezdxf ring contours (`jacket_section.dxf`).
- `jacket_report(section, classification, profile, config)` - summary numbers.
- `JacketSection`: z_mm/inner_radius_mm/outer_radius_mm + `ring_points()`,
  `volume_mm3()`, `surface_area_mm2()`, `as_dict()`.

### 4.9a `step6c_cad3d.py` - true 3D curved bodies (unit-by-unit 3D modeling)
- `ElbowJacketParams(bend_radius_mm, tube_radius_mm, arc_span_deg, clearance_mm,
  thickness_mm)` — geometry + jacket build params; `.inner_radius_mm = tube +
  clearance`, `.outer_radius_mm = inner + thickness`,
  `.expected_volume_mm3() = span_rad * Rc * pi*(ro^2-ri^2)` (developable torus,
  so it equals the unrolled straight jacket volume).
- `build_elbow_jacket(params) -> cq.Shape` — the REAL curved elbow jacket as a
  torus-sector shell in a canonical frame (bend arc in XY plane, sweep axis Z,
  arc spanning theta in [0, span_deg] from +X).
- `export_elbow_jacket(params, path)` — builds + writes **STEP AP214** and
  returns a dict with measured volume, expected volume, volume deviation frac,
  step file size (self-verifying).
- **Construction is primitive-safe on the Py3.13 OCC build** (no
  `BRepPrimAPI_MakeRevol` on planar faces — broken there — and no cross-segment
  Boolean unions): full annulus torus = `MakeTorus(Rc,ro)` **minus**
  `MakeTorus(Rc,ri)` (one exact boolean), then trimmed to the arc sector by two
  planar half-space `Common` cuts. Volume verified exact.
- `elbow_3d_available(detail)` — True when `classification.detail` carries the
  bend params.
- `ReducerJacketParams(od_inlet_mm, od_outlet_mm, reducer_length_mm,
  clearance_mm, thickness_mm)` — `.from_classification(detail, config)` reads
  `od_inlet_mm/od_outlet_mm/reducer_length_mm` from the reducer detail;
  `.expected_volume_mm3()` is the exact frustum shell formula
  `pi*L/3*(Ro1^2+Ro1*Ro2+Ro2^2 - Ri1^2-Ri1*Ri2-Ri2^2)`.
- `_cone_shell_shape(ro1, ro2, ri1, ri2, length)` — `MakeCone(ro1,ro2)` (both
  made larger-at-base) **minus** `MakeCone(ri1,ri2)` via one `BRepAlgoAPI_Cut`,
  then translated to centre (Z by -L/2). No revolve needed; volume matches the
  formula to ~0 (`volume_deviation_frac` ~ -0.0).
- `build_reducer_jacket(params)` / `export_reducer_jacket(params, path,
  product_name=None)` — cone-shell STEP AP214, self-verifying measure dict
  (family="reducer", solid="cone_shell", volume/expected/deviation/step bytes).
- `reducer_3d_available(detail)` — True when detail carries
  `od_inlet_mm`/`od_outlet_mm`/`reducer_length_mm`.
- Wired into `run_phase2`: for `family == "elbow"` with valid detail it writes
  `artifacts/jacket_3d.step` + `report["steps"]["cad3d"]` (non-fatal on failure;
  the straight `jacket.step` + flat panels stay for CNC); `family == "reducer"`
  dispatches to the cone-shell export the same way.

### 4.9b `step6d_bom.py` - material / thickness / thermal merge (BOM + STEP id)
- `write_step(shape, out_path, product_name=None)` - AP214 STEP write via
  `STEPControl_Writer`; when `product_name` is set it is applied as
  `write.step.product.name` **before** `Transfer` (the only point OCCT emits the
  product), so the STEP carries the engineering identity.
- `step_product_name(part, material=None)` - ASCII product name
  (`KJ-ELBOW-OD114.3-S92-R400-MINERALWOOL`); honours `family`/`part_family`
  and flattens `detail` keys (bend radius / span). Reducers emit the
  `OD<inlet>-OUT<outlet>` pair (`KJ-REDUCER-OD166.1-OUT115.2-MINERALWOOL`).
- `build_bom(BomParts) -> dict` - `artifacts/bom.json` schema v1: doc/product/
  part/jacket (material, sheet thickness, clearance, OD, area, volume)/thermal/
  deliverables.
- `export_step` and `export_elbow_jacket` accept a `product_name` argument;
  `run_phase2` derives it from the thermal-spec material and writes
  `artifacts/bom.json` + `report["steps"]["bom"]`.

### 4.10 `step7_flatten.py` - CNC panels
- `flatten_section(section, seam_allowance_mm=20.0) -> panels` - one exact
  rectangle per axial band (circumference x height) + seam allowance.
- `export_flat_panels_dxf(panels, path)` - `jacket_flat_panels.dxf`.
- `flatten_report(section, panels, seam_allowance_mm, dxf_path)` -> dict (also
  saved as `flat_panels.json`).

### 4.11 `step8_thermal.py` - insulation sizing
- `MATERIALS` catalogue (5 materials: max service C + k W/mK):
  elastomeric_foam (110 C, 0.037), mineral_wool (650 C, 0.040), glass_fiber
  (540 C, 0.045), ceramic_fiber (1260 C, 0.12), silica_fiber (1450 C, 0.18).
- `select_material(operating_temp_c, preferred=None)` - first catalogue entry
  whose ceiling clears the temp (unless a preferred material is supplied).
- `thermal_report(operating_temp_c, od_mm, clearance_mm, target_surface_c,
  ambient_c, h_w_m2k, min_thickness_mm, preferred_material) -> ThermalSpec`
  Steady-state cylindrical conduction + convection:
  `q' = (T_hot - T_amb) / ( ln(r2/r1)/(2 pi k) + 1/(2 pi r2 h) )`,
  `T_s = T_amb + q' / (2 pi r2 h)`; thickness `t` found by bisection so the jacket
  outer surface reaches the target temperature. Deterministic, offline,
  reproducible.

### 4.12 `ml_classify.py` - PointNet (torch, optional)
- `PointNetClassifier(n_classes)` / `forward(pts)` - 3 classes by default
  (valve/flange/sleeve); class-weighted training.
- `sample_fixed_points(points, n=2048, seed)` - deterministic fixed sampling.
- `build_tensors(points_list, labels, ...)`, `train_model(...)`, `_accuracy(...)`,
  `predict(tensor_pts, model)`.
- `default_model_path()`, `load_ml_model(path) -> (model, meta)` - meta has
  `classes`, `n_points`, `mean_acc`.
- `classify_cloud_ml(points, model_path=None, hint=None) ->
  (ClassificationResult, aligned_points)`.
- **Current model:** `models/kjacket_vfs.pt`, trained on 7-family Pipework,
  **97.02 % +- 1.52 %** (5 object-level train/val splits).

### 4.13 `validation_pipework.py`
- `load_xyz(path) -> (N,3)` - whitespace XYZ; skips a leading count line if the
  plain parse fails.
- `normalize_units(points, meter_threshold_units=5.0)` - **centres** the cloud
  and **x1000 if extent < 5.0** (metres -> mm). Mandatory before cleanup/voxel
  on raw TLS data.
- `voxel_downsample(points, voxel_mm)` - numpy-only uniform grid.
- `limit_points(points, budget)` - deterministic cap.
- `classify_one(points, config)`, `validate_scan(path, config, voxel_mm=2.0,
  budget=250_000) -> ScanVerdict`, `run_validation(...) -> ValidationSummary`,
  `summarize(...)`.
- Maps Pipework dirs -> families: Pipe->sleeve; Valve/Safety Valve->valve;
  Flange/BlindFlange/Flange WN/OrificeFlange->flange.

---

## 5. Orchestrators

### 5.1 `pipeline.run_phase1(scan, metadata_path, job_root, config=None) -> report dict`
Steps:
1. `ingest_scan` -> `processed/scaled_points.npy`, `processed/ingest.json`.
2. Measurement pass: optional `voxel_downsample` -> `cleanup_cloud` ->
   `_classify_points` -> `build_profile`.
3. **`_classify_points`** - elbow pre-pass (`try_classify_elbow`) FIRST; then ML
   (if `use_ml_classifier`) with geometric fallback; else geometric.
4. Optional 2nd pass **scale recalibration** (`_recorrection_factor`): if the
   reference OD is known and the measured OD deviates > 5 %, rescale cloud x
   `k = ref/measured` and re-run the measurement pass (hull-based OD for
   flange/valve, median OD for sleeve).
5. QA gates -> `qa_report.json`, `phase1_report.json`.

Artifacts: `processed/{scaled_points,subsampled_points,clean_points,aligned_points}.npy`,
`processed/{ingest,subsample,cleanup,classification,profile,canonical_profile}.json`.

### 5.2 `pipeline2.run_phase2(job_root, config, seam_allowance_mm=20.0, thermal=None) -> report`
Reads `processed/canonical_profile.json` + `processed/classification.json` ->
`build_jacket_section` -> `export_step` (`artifacts/jacket.step`) + `export_dxf`
(`jacket_section.dxf`) -> `flatten_section` (`jacket_flat_panels.dxf`,
`flat_panels.json`) -> optional `thermal_report` (`thermal.json`). Writes
`phase2_report.json`.

- `run_phase2_flatten(job_root, config, seam_allowance_mm)` - standalone flatten.
- `run_phase2_recon(job_root, depth=9, method="revolve")` - standalone recon (Open3D).

### 5.3 `io.ensure_job_layout(job_root)`
Creates `{root, raw, processed, reports, artifacts}`.

---

## 6. Data contracts & configuration

### 6.1 `ScanMetadata` (from `metadata.json`)
Fields: `job_id, client_code, equipment_type_hint, calibration_source,
expected_pipe_outer_diameter_mm, depth_unit_scale, camera_model, scan_mode,
notes, extra`. Unknown keys are preserved via `extra`.

### 6.2 `Phase1Config` (src/kjacket/config.py)
| field | default | meaning |
|---|---|---|
| voxel_size_mm | None | pre-cleanup downsampling |
| curvature_k / keep_curvature_quantile | 16 / 0.90 | edge-preserving subsample |
| k_neighbors / sor_alpha / min_radius_neighbors | 30 / 1.5 / 15 | SOR + ROR |
| radius_mm | None | ROR radius (None -> adaptive) |
| slice_spacing_mm / min_points_per_slice | 5.0 / 8 | profile slicing |
| min_points / max_removed_ratio / scale_tolerance | 50_000 / 0.45 / 0.05 | QA gates |
| use_ml_classifier / ml_model_path | False / None | ML override |
| enable_elbow / elbow_min_confidence | True / 0.5 | elbow pre-pass |
| enable_reducer / reducer_min_confidence | True / 0.55 | taper-band detector gate |

`as_dict()` / `from_dict()` round-trip; CLI `--json` overrides from file.

### 6.3 `Phase2Config`
`clearance_mm=10.0` (jacket gap over OD), `thickness_mm=2.0` (wall),
`axial_cover_mm=0.0`, `step_extension_mm=0.0` (reserved), `decimate_mm=0.0`
(0 = full profile resolution).

### 6.4 Result dataclasses (`models.py`)
`IngestResult` (+`deferred_reference`), `CleanupResult`, `ClassificationResult`
(`part_family` in `{"sleeve","flange","valve","elbow","reducer","unknown"}`),
`ProfileResult`, `QaReport`.

---

## 7. Input formats & scan handling

### 7.1 Supported scan formats (all tested)
`PLY, OBJ, STL, GLB, GLTF, OFF, XYZ, PCD`. Meshes via `trimesh`; scenes
flattened to densest geometry; PCD native loader supports ASCII + binary (not
`binary_compressed`). `find_scan_file` looks for `scan.* / mesh.* /
point_cloud.*` then any supported file.

### 7.2 Scale & units (critical!)
- Raw TLS scans are often **metres with huge plant offsets**.
- `normalize_units` (centres + x1000 if extent < 5.0) in `validation_pipework`;
  applies to the Pipework harness.
- `step1_ingest.compute_scale_factor` applies global scale from metadata
  (`depth_unit_scale`, or reference OD) - read the code before touching this.
- Everything downstream expresses **mm**.

---

## 8. Tests

`python -m pytest tests -q` -> **54 collected, 52 passed, 2 skipped** (Open3D
recon runs only in .venv310).

| Test class | covers |
|---|---|
| TestStep1Ingest (2) | scale calibration / ingest result |
| TestStep2Cleanup (1) | cleanup_cloud |
| TestStep3Classify (2) | classify_cloud geometric |
| TestSubsample (2) | voxel_downsample edge preservation |
| TestPipeline (2) | run_phase1 end-to-end (sleeve) |
| TestMLClassifierOverride (2) | ML path + fallback |
| **TestElbowDetect (8)** | detect 90/45/22.5/180/60 (Rc150/30/Rc150/90/Rc1000), reject straight/flange/valve, unroll geometry, end-to-end elbow via run_phase1 |
| **TestReducerDetect (4)** | clean cone / cone-with-stubs (ODs+length), reject flange + straight sleeve |
| **TestReducerJacket3D (4)** | ReducerJacketParams.from_classification, frustum volume vs formula, STEP export, reducer_3d_available |
| **TestReducerEndToEnd (1)** | scan -> phase1 reducer (conf ~0.98) -> phase2 cone_shell + BOM REDUCER/OUT/MINERALWOOL, ODs ±3mm |
| TestSupportedFormats (1) | all 8 formats ingest |
| TestJacketSection (5) | section build, decimate envelope safety, volume, ring points |
| TestReconstructSkip (3) | skip when Open3D missing |
| TestCdExport / TestFlattenPanels / TestThermalSizing / TestPhase2Extended / TestBomMerge (1+3+2+3+2) | STEP / DXF / flatten / thermal / phase2 / BOM+STEP product name |

Helpers in test_phase1: `_make_straight_pipe`, `_make_elbow` (synthetic
healthy/slim/stubby variants).

---

## 9. Data

- **`data/datasets/pipework_full/`** (2.55 GB, 17 families, 4,644 `.xyz`):
  Elbow 90 (1,158), Elbow non-90 (183), Valve (684), Flange (513),
  Flange WN (873), BlindFlange (222), OrificeFlange (9), Pipe (72), Cross (15),
  Tee (342), Tee RED (165), Reducer CONC (210), Reducer ECC (72),
  Reducer Insert (18), Olet (18), Strainer (75), Safety Valve (15).
  Source: DHMun / Korea Univ.
  `https://drive.google.com/file/d/1CtWhJVi-Sycul312dGTrKigyUyw8YPO7`
  (2.55 GB zip, `tools/7zr.exe` can extract large zips).
- **`data/datasets/pipework/`** - the original 7-family subset used to train the
  current ML model (valve/flange/sleeve only, no elbows).
- **`data/synthetic/`** - flange_test, sleeve_test (synthetic scans).
- **`data/input/`** - experimental scans (chair.png ...).
- **`models/kjacket_vfs.pt`** - PointNet checkpoint (97.02 %).
- **`jobs/`** - per-scan job roots (flange_test, flange_v4/v5/v6, sleeve_test,
  sleeve_v4/v5/v6/v6b ...).

---

## 10. Current status summary (what a new engineer must know)

**Working & tested:**
- Full CLI pipeline (apply/cad/flatten/thermal/validate/recon).
- STEP AP214 export (verified: 586 KB, AP214 header, CARTESIAN_POINT present).
- Elbow detector: 10/10 on synthetic benchmarks (22.5-180 deg, Rc/r up to 17.5,
  Rc error <= 3 mm); rejects straight/flange/valve.
- Elbow detector on REAL Pipework: **69/80 (86 %)** (Elbow 90 95 %, Elbow non-90
  78 %) — robust torus fit (`elbow_robust_fit=True`, default) + gates
  recalibrated for real clouds (Rc/r >= 1.2, torus_rel < 0.15, w_ratio <= 1.35).
- phase1_report.json carries full elbow geometry for elbow family
  (bend_radius_mm / arc_span_deg / tube_radius_mm / recommended_mitre_segments /
  arc_length_mm …).
- **Accuracy (T2, 9-case synthetic calibration set)**: OD RMS = 0.62 mm,
  jacket RMS deviation = 0.31 mm — both under the <= 1 mm target. Root fix:
  `step4_profile._slice_diameters` replaced ConvexHull (noise-bristle OD bias
  +1..4 mm) with family-aware radial estimators — shell: median of [5,95] %
  band; disc (flange/valve): median of [98,100] % rim band.
- **Gap QA**: `run_phase2` now emits `artifacts/gap_report.json` +
  `report["steps"]["gap"]` (NORSOK M-004 < 1.5 mm standard, K-JACKET target
  <= 1 mm). Full Phase-2 on elbow verified end-to-end (STEP + DXF + flatten +
  thermal + gap).
- **True 3D curved elbow (step6c_cad3d)**: `run_phase2` on elbow emission also
  builds `artifacts/jacket_3d.step` — a real torus-sector shell (annulus swept
  along the Rc arc), constructed from `MakeTorus` minus `MakeTorus` plus two
  half-space trims, **volume exact** (deviation 0.0; the 90-fixed trim bug that
  truncated e.g. 92° sectors to 90° is fixed — the trim is now span-parametric).
  This is the first unit of the unit-by-unit 3D modeling (وحدة وحدة) work; the
  reducer is the second unit (done), straight/tee/sleeve-cap follow.
- **Material/thickness/thermal merge (step6d_bom)**: every `run_phase2` emits
  `artifacts/bom.json` (schema v1) and embeds the engineering product name in
  the STEP body — e.g. `KJ-ELBOW-OD114.3-S92-R400-MINERALWOOL` — material taken
  from the thermal spec (mineral_wool at 300 °C).
- **Reducer unit (step3c_reducer + step6c_cad3d)**: `detect_reducer` recovers
  inlet/outlet ODs + length on clean cones and stubbed cones (end OD via plateau
  median when flat, else taper-line extrapolation); reducer e2e confidence
  ~0.98, inlet/outlet within ±3 mm. `_cone_shell_shape` (`MakeCone − MakeCone`
  + `Cut`) gives a true frustum-shell 3D jacket with `volume_deviation_frac ≈ 0`;
  BOM product `KJ-REDUCER-OD166.1-OUT115.2-MINERALWOOL`. Elbow gate now enforces
  constant cross-section; ingest defers cylinder-model calibration on
  tapered/curved bodies.
- ML PointNet on 7 families: 97.02 % +- 1.52 %.
- 52/54 tests green (2 skipped — Open3D-only).

**Historical issue (fixed):**
- The elbow detector previously failed real Pipework elbows: attached straight
  stubs / weld joints / adjacent flanges skewed the arc-centre fit and inflated
  `r` (reported OD), failing the `Rc/r` gate (Elbow 90 blocks). Fixed via
  iterative trimmed torus fit (`_robust_torus_fit`) + gate recalibration;
  benchmark now 86 % on 80 elbows. Remaining misses are span/planar/confidence
  rejects, documented per-file in `artifacts/bench_elbow_recalibrated.json`.

**Accuracy targets:**
| metric | target |
|---|---|
| family classification (17 families) | >= 96 % (SE-PseudoGrid: 96.25 %) |
| tube OD | <= 0.5 mm vs catalog |
| jacket <-> scan RMS | <= 1 mm (NORSOK gap < 1.5 mm) |
| zero-gap in SolidWorks | no gap |
| scale calibration | caliper / calibration target (Phase C) |

---

## 11. Quick command cheat-sheet

```powershell
# Phase 1 on a scan (global python)
python -m kjacket apply data\input\flange_stepped.xyz --metadata meta.json

# Phase 2 -> STEP + DXF + thermal (global)
python -m kjacket cad jobs\flange_v6 --operating-temp 200

# Validation harness on the full dataset
python -m kjacket validate data\datasets\pipework_full --per-family 20 --print

# Elbow benchmark (real Pipework)
python -m tools.bench_elbow_pipework --n 40

# Tests
python -m pytest tests -q
```