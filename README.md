# K-JACKET

An **offline** software pipeline that generates **thermal insulation jackets** for industrial pipes and fittings from a **3D scan** (pipes, elbows, flanges, valves inside plants).

**Scenario:** on-site scanner (LiDAR / Blue Structured Light) → point cloud → classify the part type + extract dimensions → **zero-gap** jacket → **STEP (AP214)** file that opens in SolidWorks at ≤ 1 mm quality → **DXF** for CNC cutting panels → thermal insulation thickness calculation → QC report.

---

## 1) Why this project

- Traditional workflow: manual measurement of every fitting on site + drawing the jacket by hand + sending to the factory. Slow and error-prone.
- Value: a single scan → ready-to-manufacture STEP/DXF at ≤ 1 mm accuracy (tighter than the standard insulation gap permitted by NORSOK M-004 / JIP33, which allows up to 1.5 mm).
- Runs **fully offline** (even inside a plant enclosure, no internet) — a required item in the K-FLEX client SOW (Phase 2: portable on-site device).

---

## 2) Pipeline architecture

```
Scan (PLY/OBJ/STL/GLB/GLTF/OFF/XYZ/PCD)
   │
   ▼
(1) Ingest ............ load + scale calibration (reference image or metadata) to mm
   ▼
(2) Cleanup ........... outlier removal (SOR + ROR) + optional voxel downsampling
   ▼
(3) Classify .......... determine part type:
      • Geometric PCA / tube-likeness  (valve / flange / sleeve)
      • step3b Elbow (torus)  ← elbow detector (pre-pass before ML)
      • PointNet ML (optional, 1024 points) with geometric fallback
   ▼
(4) Profile ........... cross-sections → canonical profile  (z_mm ↔ diameter_mm)
   ▼
(5) QA ................ acceptance gates (point count / noise / scale tolerance)
   ▼
(6) CAD (STEP AP214) ............ parametric jacket section
(7) Flatten (DXF for CNC) ....... developable panels (exact rectangles)
(8) Thermal ............ insulation thickness from operating conditions
   ▼
Final files: jacket.step / jacket_section.dxf / jacket_flat_panels.dxf
             flat_panels.json / thermal.json / recon_mesh.ply + JSON reports
```

---

## 3) How to run

Primary interface: `python -m kjacket` from the project root.

```powershell
# ============= Phase 1: scan → classify + profile + QA =============
python -m kjacket apply <scan> --metadata meta.json
python -m kjacket apply <scan> --scan-dir <dir>            # auto-discovers scan.*
python -m kjacket apply <scan> --ml-classifier             # uses ML (3.10 env)

# ============= Phase 2: jacket + STEP + DXF =============
python -m kjacket cad <job_root>                            # STEP AP214 + DXF
python -m kjacket cad <job_root> --operating-temp 200 -a 25 -v 4.0   # + insulation
python -m kjacket flatten <job_root>                        # CNC panels only
python -m kjacket thermal 114.3 --operating-temp 200       # thickness only

# ============= Reconstruction (visual QA, needs Open3D) =============
python -m kjacket recon <job_root> --method revolve|poisson

# ============= Validation on public Pipework dataset =============
python -m kjacket validate <pipework_root>
```

**Outputs:** `phase1_report.json`, `qa_report.json`, `phase2_report.json`, `phase2_flatten_report.json`, `thermal.json`.

---

## 4) Data

### 4.1 Public Pipework dataset (academic benchmark — Korea Univ. EIF Lab / DHMun)

An established research dataset (4,644 XYZ point clouds from real plants):

| Family | Count | | Family | Count |
|---|---:|---|---|---:|
| **Elbow 90** | 1,158 | | **Reducer ECC** | 72 |
| **Elbow non-90** | 183 | | **Reducer Insert** | 18 |
| Valve | 684 | | Tee | 342 |
| Flange | 513 | | **Tee RED** | 165 |
| Flange WN | 873 | | Olet | 18 |
| BlindFlange | 222 | | Strainer | 75 |
| OrificeFlange | 9 | | Cross | 15 |
| Pipe | 72 | | Safety Valve | 15 |

- Full version downloaded to `data/datasets/pipework_full/` (2.55 GB).
- Contains **1,341 elbows** — the only way to test the elbow detector on real data (client scans not yet available).

### 4.2 Local data (before the full download)

- `data/datasets/pipework/` — 7 families only (no elbows) — used to train the current ML model.
- `data/synthetic/` — synthetic data (flange_test, sleeve_test) with straight pipes and elbows.
- `data/input/` — experimental client scans + calibration targets.

---

### 4.3 Getting the data after cloning

`data/` is not stored in git (about 18 GB on the development machine). Run these from the project root, in PowerShell.

**Step 1: Pipework dataset (required, 2.55 GB zip)**

1. Download the zip from [Google Drive](https://drive.google.com/file/d/1CtWhJVi-Sycul312dGTrKigyUyw8YPO7).
2. Save it as `data\datasets\pipework_original.zip`.
3. Extract it so that the family folders sit directly under `data\datasets\pipework_full\` (for example `data\datasets\pipework_full\Elbow 90\`). There are 17 family folders.

**Step 2: 7-family subset (only for retraining the valve/flange/sleeve model)**

```powershell
foreach ($f in "BlindFlange","Flange","Flange WN","OrificeFlange","Pipe","Safety Valve","Valve") {
    Copy-Item "data\datasets\pipework_full\$f" "data\datasets\pipework\$f" -Recurse
}
```

**Step 3: generated data (nothing to download)**

```powershell
python scripts\gen_synthetic.py --kind sleeve --out data\synthetic
python scripts\gen_synthetic.py --kind flange --out data\synthetic
python tools\make_calib_set.py                     # data\synth_calib
python -m tools.prepare_elbow_data --seed 42       # data\elbow_classifier (needs step 1)
```

**Step 4: vision-language model (only for `src\step1b_vlm.py`, about 3.3 GB)**

```powershell
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct-AWQ', local_dir='data/models/qwen25vl3b_awq')"
```

`src\step1b_vlm.py` expects the project at `E:\poc`; if you cloned it elsewhere, edit `MODEL_PATH` in that file.

The trained classifiers in `models\` come with the repository. Experimental scans in `data\input\` have no download source; ask the project owner for them.

---

## 5) Current development status (important for the engineer)

### ✔ Completed and tested
| Item | Result |
|---|---|
| Full CLI pipeline (8 SOW steps) | ✔ works |
| Geometric classification (valve/flange/sleeve) | ✔ 58.05% on real Pipework |
| **PointNet ML** | **97.02% ± 1.52%** on 7 families (`models/kjacket_vfs.pt`) |
| Elbow detection (Torus-Sector) | ✔ 10/10 on synthetic (22.5°–180°, Rc/r up to 17.5) |
| Correct rejection of straight pipe/flange/valve | ✔ |
| STEP AP214 → 586 KB with CARTESIAN_POINT | ✔ opens |
| DXF CNC panels + thermal calculation | ✔ |
| All 8 input formats | ✔ (automated tests) |
| Test suite | **35 Passed + 2 Skipped** (skipped = Open3D) |

### ⚠ Currently being tuned (why we downloaded full Pipework)
The elbow detector works **excellently on synthetic data** but on **real data** (Pipework) needs additional tuning:
- Cause: real plant clouds are not clean elbows — they include **attached straight stubs**, weld joints, sometimes adjacent flanges, which skew the arc-circle fit and inflate the estimated tube radius (`r`).
- A benchmark script was added: `tools/bench_elbow_pipework.py` — runs the detector on a representative sample (40/family) and reports the rejection reason per file.
- Last measurements on a small sample: 90° elbows fail on the `Rc/r` gate; non-90 elbows pass partially. **Next: more robust fitting (trimming) + gate recalibration.**

### ▶ Next steps (summary of `docs/TASK_PLAN.md`)
1. **T1.x** — close elbow detection on real Pipework data (fit + gates).
2. **T0.3/T0.5** — synthetic generator for sleeve/vessel and cut sheets.
3. **T1.5** — Dispatcher (auto-routing for all 17 families).
4. **T1.6/T1.7** — Reducer and Tee (priority after elbows).
5. **T2.x (Phase B)** — ≤ 1 mm benchmark (jacket ↔ scan RMS) + Gap report per NORSOK.
6. **T3.x** — real client scans + caliper measurement (scale & clearance calibration).
7. **T0.2** — programmatic STEP verification (pythonocc-core) without SolidWorks.

---

## 6) Environments (very important for running)

| Environment | Python | Use |
|---|---|---|
| **global `python`** | 3.13 | Main runtime: cadquery 2.8, ezdxf, trimesh, scipy, numpy, torch 2.7.1+cu128 |
| **`.venv310`** | 3.10.11 | *Only* `apply --ml-classifier` and `recon` (has torch 2.13.0+cu126 + **Open3D**, no cadquery) |

> Note: no CadQuery in the 3.10 env — `cad`/`flatten` commands run in global only.

**Initial setup (once):**
```powershell
# global env
pip install cadquery ezdxf trimesh scipy numpy torch
# .venv310
\.venv310\Scripts\pip install torch open3d
```

---

## 7) Useful scripts

| Script | Purpose |
|---|---|
| `tools/bench_elbow_pipework.py --n 40` | Measures elbow-detector pass rate on Pipework + per-file rejection reasons (`--out artifacts/bench_elbow.json`) |
| `tests/test_phase1.py` | 35 tests: classification + elbow detection + dimensions + input formats |
| `tests/test_phase2.py` | CAD/DXF/STEP tests |
| `docs/roadmap.md` | Full timeline (Phases A→E) |
| `docs/TASK_PLAN.md` | Task breakdown (T0.1…T5.1) |
| `docs/TIER2_RESEARCH.md` | Research on benchmarks, sources, literature accuracy |

Run tests:
```powershell
python -m pytest tests -q
```

---

## 8) Gates and thresholds

All values centralized in `src/kjacket/config.py`.
- **QA:** min points 50,000, removal ratio ≤ 0.45, scale tolerance ≤ 5%.
- **Elbow** (`enable_elbow: bool = True`): `Rc/r ∈ [1.45, 30]`, bend angle `10°–300°`, planarity `≤ 1.25`, torus-RMS `< 0.10`, confidence ≥ `0.5`.

---

## 9) Accuracy targets (benchmarks)

| Metric | Target | Reference |
|---|---|---|
| Family classification (17 families) | ≥ 96% | SE-PseudoGrid 96.25% (AutoCon 2022) |
| Tube OD | ≤ 0.5 mm | compared to catalog |
| Jacket ↔ scan (RMS) | ≤ 1 mm | insulation gap NORSOK M-004 < 1.5 mm |
| Zero-gap fit when assembled in SolidWorks | no gap | client requirement |
| Scale calibration | separately via caliper/calibration target | Phase C |

---

## 10) Folder structure

```
E:\poc\
├── src\kjacket\           # core code (modules step1..step8 + pipeline)
│   ├── step1_ingest.py    # load + scale calibration
│   ├── step2_cleanup.py   # SOR + ROR
│   ├── step3_classify.py  # geometric classification
│   ├── step3b_elbow.py    # elbow detector (torus) + unwrap
│   ├── step4_profile.py   # canonical profile
│   ├── step5_qa.py        # acceptance gates
│   ├── step6_cad.py       # STEP AP214 + jacket section
│   ├── step7_flatten.py   # CNC panels
│   ├── step8_thermal.py   # thermal insulation
│   ├── ml_classify.py     # PointNet
│   └── pipeline.py        # Phase 1 orchestration
├── tools\                 # benchmark scripts
├── tests\                 # tests
├── data\
│   ├── datasets\pipework_full\   # 17 families / 4,644 files (T0.1 download ✓)
│   ├── datasets\pipework\        # 7 families (current ML training)
│   ├── synthetic\  ├── input\    # synthetic + experimental
├── models\kjacket_vfs.pt         # ML model (97.02%)
├── artifacts\                    # experiment outputs
└── docs\                         # roadmap / task plan / research
```