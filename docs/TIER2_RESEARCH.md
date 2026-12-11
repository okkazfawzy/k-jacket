# Tier 2 — Research Landscape & Benchmarks

**Status:** live document, updated Mon 2026-09-14.

Goal: give K-JACKET a *validation* base of real industrial point clouds (valve /
flange / sleeve) and a grounded decision on the learned classifier + downstream
fit/accuracy targets.

## Validation & learned-classifier status (resolved)

- **Geometric baseline (Pipework, 174 scans): 58.05 %** — sleeve recall 86.7 %,
  flange 56.6 %, valve 42.2 % (`data/validation_report_geo_baseline.json`).
- Because the geometric heuristic is *not* enough, a **learned PointNet** was
  trained on the same data (a justified, evidence-driven Track B):
  - **97.02 % ± 1.52 %** validation accuracy across **5 object-level splits**
    (multiple scans of one physical part never cross the split -> no leakage).
    Range 95.18–98.95 %; seed 0 confusion: valve 162/0/0, flange 0/299/4, sleeve 8/0/4.
  - Class weights counter the imbalance (sleeve n≈72 vs flange n≈1.6 k): sleeve 0.700 /
    flange 0.031 / valve 0.072.
  - Model: `models/kjacket_vfs.pt`; report `data/validation_report_ml.json`; cache
    `data/ml_preprocess_vfs.npz` (points (N,1024,3), labels, objects; `allow_pickle=True`).
  - **Wired into production as an opt-in** (`apply --ml-classifier`, `config.use_ml_classifier`)
    with automatic geometric fallback, so the global CAD stack never hard-requires torch.
- **Found & fixed during this work:** the raw Pipework scans are in **metres** with
  large plant offsets -> `normalize_units` (center + ×1000 when extent < 5.0 units) is
  mandatory before any voxel/cleanup step.

## Deep research (2026-09) — competitive + technical grounding

### Competitors (commercially validated demand)
- **Dragon Jacket** — phone/tablet 3D scanning of equipment, clamshell foam
  insulation jackets cut to fit; millimeter-level; multi-layer. Direct proof the
  "scan -> exact-fit jacket" workflow is a real, sold service.
- **ERATHERM** — removable insulation jackets; multi-layer design rules.
- **ExactFlat** — 3D -> 2D *pattern making* for insulation blankets, integrates into
  SolidWorks; validates both our flattening step and the SW ecosystem tie-in.
- **Shannon Heat Shield** — exact-fit CAD/CNC blankets for marine/harsh environments.

### Gap / accuracy criterion (our QA metric)
- **NORSOK M-004 / API 677 / JIP33** guidance: "the gap between the jacket and the
  insulated surface must be less than **1.5 mm**". Our client target (≤ **1 mm**)
  is tighter; Phase B's Gap QA report must compare against the 1.5 mm rule + 1 mm target.
- Revived-surface reconstruction literature reaches **RMS < 0.3 mm** on the generatrix
  axis of known SOR (Liu 2019); Sun 2014 B-spline revolve 0.19 mm deterministic.
  Our `revolve` recon reports shell RMS ≈ 1.7 mm on real-noise synthetic scans ->
  the gap to close in Phase B is real but bounded (cleanup + axis fit + calibration).

### Surface-of-revolution reconstruction methods
- Axis detection from normals: Pottmann linear-complex, RANSAC cylinder, then
  generatrix (profile) extraction -> our `choose_axis` (tightest radial profile) +
  B-spline radial profile is the deterministic analogue.
- For **developable** revolved bodies (our per-band cylinders) flattening is
  **exactly zero-strain**: band -> rectangle of (2πR, Δz). Darts/gussets are only
  needed at non-developable transitions; ExactFlat charges for exactly this capability.

### CAD / SolidWorks interop
- CadQuery (OCCT kernel) exports **STEP AP203/AP214 with mm units**, importing
  cleanly in SolidWorks/Fusion/Onshape (Paramesh AI ships the same route). Keystone:
  analytic B-reps (our revolve rings), not tessellated shells. No cross-segment
  Booleans on the OCC py3.13 build -> ring compound is the robust route (already adopted).

### Datasets (availability)

| Dataset | Content | Fits our families | Size / access | Status |
|---|---|---|---|---|
| **Pipework (DHMun)** | 4,647 segmented PCDs, **17 fitting types incl. Elbow30/45/90/180** (1,341 elbow); 699 valve, 1,620 flange, 72 pipe | ★★★ exact match; **has elbow** | dhmun.net / Google Drive | Local copy has only **7/17 families (NO elbow)** — full set needed |
| **Pipework-new (HKUST)** | canonicalized (ModelNet40-style) train/test split of the full 17-class Pipework | ★★★ (pre-aligned, includes elbow classes) | SE-PseudoGrid repo sharepoint | **candidates for elbow train/test** |
| **CLOI (Cambridge)** | 12,125 clusters, 10 classes (elbows, flanges, valves…), 140M labeled pts, TLS | ★★★ incl. elbow (15 %) | api.repository.cam.ac.uk | secondary real benchmark |
| **DeepPipes** | 2,000 pipe scenes, .PTS + .SEG with per-point axis + **radius label (23 OD classes 73–920 mm)** | ★★ (pipe OD ground truth) | github.com/wzsdu/DeepPipes_Dataset | axis/radius GT source |
| **Industrial3D** | 612M labeled pts, 12 MEP classes (incl. Elbow), TLS 6 mm | ★★ (elbow is a class) | github.com/PointCloudYC/Industrial3D | semantic seg; watch |
| **MR-MEP** | HoloLen2 MR captures + BIM, 382 components | ★ (noise-realistic) | ISARC 2025 | noise/robustness sanity |
| **SIP-17** | synthetic + real RGB images of 17 industrial parts | ★ (2D) | github.com/BilalTalha/SIP-17 | not needed |
| **BenediktBeigang** | synthetic pipe-system PCD generator (Blender + Blainder Range Scanner) | ★★ (synthetic, label per point) | github.com/BenediktBeigang | synthetic sanity |

## Elbow / bend detection — research baseline (2026-09)

- **Torus-sector fitting (our `step3b_elbow`) is the literature-standard primitive**
  for bends: RANSAC/primitive fitting (Schnabel; Li 2025 *Sci. Rep.* cylinder probing;
  Kim & Mun 2020 AutoCon elbow recognition). Rc/r, span, out-of-plane spread gates
  match how the field distinguishes bends from straight runs.
- Accuracy anchors from the literature: cylinder fitting RMS **< 0.1 mm**
  (Li 2025, Tfit=5000); control-point detection on incomplete pipes **0.067 mm**
  (Zhang 2024); full scene scan→BIM spatial error **within 7 mm** (Wang 2026) —
  our jacket-to-scan **≤ 1 mm** sits between primitive-level and scene-level, realistic
  for a single spatially-resolved fitting family but must be gated PCA/cleanup/calibration.
- **Synthetic→real transfer is validated in the field** (Pečur et al. 2024): train on
  CAD-rendered clouds via Helios++ virtual TLS (beam divergence + scanner noise + self
  occlusion), infer on real LiDAR. Justifies our plan: retrain elbow/family classifier on
  the full Pipework + a Helios++-style noisy synthetic set BEFORE on-site data.

## STEP verification without SolidWorks (resolves T2.4 block)

- **pythonocc-core** `STEPControl_Reader` opens STEP AP203/AP214 and, with
  `BRepAdaptor_Surface`, enumerates faces and classifies **plane / cylinder / torus**
  with location, axis, radius — exactly the checks needed to accept our `jacket.step`
  (1 solid, correct OD, ring tori, mm units) without a SolidWorks seat.
- Alternative lighter path: `steputils`/`ifcopenshell` textual parse + geometric
  invariants (volume via CADQuery re-import); pythonocc is the strict B-rep route.
- Materials: pythonocc-core wheels exist for py3.10 (`.venv310`) — install target.

## Learned-method context from the literature
- **SE-PseudoGrid** on canonicalized Pipework-new: **OA 96.3 %, avgAcc 97.5 %**
  (Yin et al., HKUST 2022) — the strongest published number; our 97.02 % on raw
  non-canonicalized data is in the same class, which is a good sanity anchor.
- **Boundary-CB** on Industrial3D: 55.74 % mIoU; tail classes weak (Valve 47.32) —
  shows fully learned SOTA remains poor for tiny/occluded parts; our
  geometric fallback + QA gates are the safety net.
- **Point2Cyl / TransCAD**: learned reverse-engineering of primitives/CAD sequences —
  future option if we want learned primitive extraction beyond the deterministic spline.

## Next actions
1. **Download full Pipework (17 classes, incl. elbow)** — the local copy has only 7
   families; the canonicalized HKUST split adds the missing **elbow** families needed
   for training + testing the elbow detector/classifier on real data.
2. **Phase B (accuracy)**: benchmark jacket vs scan RMS across the Pipework test set;
   emit Gap QA vs 1.5 mm (NORSOK) / 1.0 mm target; **verify STEP via pythonocc-core**
   (installs into `.venv310`), removing the SolidWorks block.
3. **Synthetic noise modeling** (Helios++-style / Blender Range Scanner) if on-site data
   stays scarce — backed by the validated synthetic→real transfer in the literature.
4. **Phase C (real data)**: calibrate against real K-FLEX scans + caliper checks.
5. Keep `ml_classify` inference aligned with training preprocessing (units -> choose_axis -> unit-scale -> 1024-sample) whenever a new checkpoint is trained.

See also `docs/roadmap.md` and `docs/dependencies.md`.