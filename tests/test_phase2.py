"""
Run with::

    python -m unittest discover -s tests -v
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kjacket.config2 import Phase2Config
from kjacket.pipeline import run_phase1
from kjacket.pipeline2 import run_phase2, run_phase2_flatten
from kjacket.step5b_reconstruct import _fit_profile_spline, _radial_profile, shell_deviation
from kjacket.step6_cad import build_jacket_section, decimate_section, export_step
from kjacket.step7_flatten import export_flat_panels_dxf, flatten_section
from kjacket.step8_thermal import thermal_report

import numpy as np  # noqa: E402


def _sleeve_profile() -> dict:
    z = [-150.0, -145.0, -140.0, 140.0, 145.0, 150.0]
    return {"z_mm": z, "diameter_mm": [114.3] * len(z)}


def _make_elbow(Ra, R, span_deg, n=60_000, seed=5):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, np.radians(span_deg), n)
    phi = rng.uniform(0, 2 * np.pi, n)
    r = R + rng.normal(0, 0.6, n)
    cx = Ra * np.cos(th)
    cy = Ra * np.sin(th)
    pts = np.stack([
        cx + r * np.cos(phi) * np.cos(th),
        cy + r * np.cos(phi) * np.sin(th),
        r * np.sin(phi),
    ], axis=1)
    return pts + rng.normal(0, 0.6, pts.shape)


def _make_reducer(od_in, od_out, length, n=60_000, seed=7):
    """Solid truncated-cone cloud, radius tapering od_in -> od_out along +z."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-length / 2, length / 2, n)
    t = (z + length / 2) / length
    r = od_in / 2 + (od_out - od_in) / 2 * t
    phi = rng.uniform(0, 2 * np.pi, n)
    pts = np.stack([
        (r + rng.normal(0, 0.6, n)) * np.cos(phi),
        (r + rng.normal(0, 0.6, n)) * np.sin(phi),
        z + rng.normal(0, 0.6, n),
    ], axis=1)
    return pts


def _make_reducer_stubs(od_in, od_out, length, n=60_000, seed=11):
    """Reducer with constant-OD end stubs (large end + cone + small end)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-length / 2, length / 2, n)
    stub = 0.15 * length
    mid_lo, mid_hi = -length / 2 + stub, length / 2 - stub
    t = np.clip((z - mid_lo) / max(mid_hi - mid_lo, 1e-9), 0.0, 1.0)
    r = np.where(z <= mid_lo, od_in / 2,
                 np.where(z >= mid_hi, od_out / 2,
                          od_in / 2 + (od_out - od_in) / 2 * t))
    phi = rng.uniform(0, 2 * np.pi, n)
    pts = np.stack([
        (r + rng.normal(0, 0.6, n)) * np.cos(phi),
        (r + rng.normal(0, 0.6, n)) * np.sin(phi),
        z + rng.normal(0, 0.6, n),
    ], axis=1)
    return pts


def _make_sleeve(od, length, n=60_000, seed=13):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-length / 2, length / 2, n)
    r = od / 2 + rng.normal(0, 0.6, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    pts = np.stack([
        r * np.cos(phi),
        r * np.sin(phi),
        z + rng.normal(0, 0.6, n),
    ], axis=1)
    return pts


class TestJacketSection(unittest.TestCase):
    def test_ring_revolve_volume(self):
        sec = build_jacket_section(_sleeve_profile(), Phase2Config(clearance_mm=20, thickness_mm=2))
        # shell (300 long, ID 77.15, OD 79.15) -> V = pi*(79.15^2-77.15^2)*300
        vol = np.pi * (79.15**2 - 77.15**2) * 300.0
        self.assertAlmostEqual(sec.volume_mm3(), vol, delta=vol * 0.03)

    def test_axial_cover_extends(self):
        base = build_jacket_section(_sleeve_profile(), Phase2Config())
        ext = build_jacket_section(_sleeve_profile(), Phase2Config(axial_cover_mm=20))
        self.assertAlmostEqual(ext.z_mm[0], base.z_mm[0] - 10.0, delta=1e-6)
        self.assertGreater(ext.volume_mm3(), base.volume_mm3())

    def test_intolerant_bad_profile(self):
        with self.assertRaises(ValueError):
            build_jacket_section({"z_mm": [0.0], "diameter_mm": [1.0, 2.0]}, Phase2Config())

    def test_decimate_collapses_constant_profile(self):
        sec = build_jacket_section(_sleeve_profile(), Phase2Config(decimate_mm=5.0))
        self.assertLessEqual(sec.n, 4)

    def test_decimate_is_envelope_safe(self):
        rng = np.random.default_rng(3)
        z = list(np.linspace(-150, 150, 41))
        od = [114.3 + float(x) for x in rng.normal(0, 0.8, len(z))]
        prof = {"z_mm": z, "diameter_mm": od}
        tol = 1.0
        full = build_jacket_section(prof, Phase2Config(decimate_mm=0.0))
        dec = build_jacket_section(prof, Phase2Config(decimate_mm=tol))
        self.assertLess(dec.n, full.n)
        ip = np.interp(np.asarray(full.z_mm), np.asarray(dec.z_mm), np.asarray(dec.inner_radius_mm))
        # envelope guarantee: decimated surface never dips below the measured
        # envelope by more than the merge tolerance (over-generation is safe).
        dip = np.asarray(full.inner_radius_mm) - ip
        self.assertLessEqual(dip.max(), tol + 1e-6)


class TestReconstructSkip(unittest.TestCase):
    def test_recon_skips_without_open3d(self):
        try:
            import open3d  # noqa: F401
        except ImportError:
            self.skipTest("open3d not available in this env")

    def test_radial_profile_recovers_constant_cylinder(self):
        rng = np.random.default_rng(0)
        z = np.linspace(-100, 100, 4001)
        r_true = 60.0
        # axis-aligned cylinder surface with ±1mm scan noise
        th = rng.uniform(0, 2 * np.pi, len(z))
        pts = np.stack([
            (r_true + rng.normal(0, 1.0, len(z))) * np.cos(th),
            (r_true + rng.normal(0, 1.0, len(z))) * np.sin(th),
            z,
        ], axis=1)
        zc, rc = _radial_profile(pts)
        # median of recovered radii close to the true 60mm
        self.assertAlmostEqual(float(np.median(rc)), r_true, delta=0.5)
        spline = _fit_profile_spline(zc, rc)
        # query in-range (spline extrapolation past the data is undefined)
        self.assertAlmostEqual(float(spline(0.0)), r_true, delta=0.5)

    def test_shell_deviation_zero_bias_on_synthetic(self):
        rng = np.random.default_rng(1)
        z = np.linspace(-80, 80, 2001)
        r_true = 45.0
        th = rng.uniform(0, 2 * np.pi, len(z))
        pts = np.stack([
            (r_true + rng.normal(0, 0.5, len(z))) * np.cos(th),
            (r_true + rng.normal(0, 0.5, len(z))) * np.sin(th),
            z,
        ], axis=1)
        try:
            import open3d as o3d
        except ImportError:
            self.skipTest("open3d not available in this env")
        zc, rc = _radial_profile(pts)
        spline = _fit_profile_spline(zc, rc)
        zs = np.linspace(z.min(), z.max(), 128)
        rr = np.asarray(spline(zs))
        ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        verts = np.stack([np.outer(rr, np.cos(ang)).T.ravel(),
                          np.outer(rr, np.sin(ang)).T.ravel(),
                          np.repeat(zs, 64)], axis=1)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        out = shell_deviation(mesh, pts)
        self.assertLess(abs(float(out["mean_mm"])), 0.5)


class TestCdExport(unittest.TestCase):
    def test_step_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            sec = build_jacket_section(_sleeve_profile(), Phase2Config())
            out = export_step(sec, str(Path(tmp) / "j.step"))
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)
            header = out.read_text(encoding="utf-8", errors="ignore")[:2000]
            # AP214 (AUTOMOTIVE_DESIGN) schema, mm units — as written by OCC
            self.assertIn("10303 214", header)


def _write_job_artifacts(tmp: Path) -> Path:
    """Create a minimal Phase 1 job (canonical profile + classification)."""
    job = tmp / "job"
    processed = job / "processed"
    processed.mkdir(parents=True)
    (processed / "canonical_profile.json").write_text(json.dumps(_sleeve_profile()), encoding="utf-8")
    (processed / "classification.json").write_text(
        json.dumps({"part_family": "sleeve", "pipe_diameter_mm": 114.3}), encoding="utf-8")
    return job


class TestFlattenPanels(unittest.TestCase):
    def test_panels_match_ring_count_and_widths(self):
        sec = build_jacket_section(_sleeve_profile(), Phase2Config())
        panels = flatten_section(sec, seam_allowance_mm=0.0)
        self.assertEqual(len(panels), sec.n - 1)
        ro = max(sec.outer_radius_mm[0], sec.outer_radius_mm[1])
        self.assertAlmostEqual(panels[0].width, 2 * np.pi * ro, delta=1e-6)
        self.assertAlmostEqual(sum(p.height for p in panels), 300.0, delta=1e-6)

    def test_seam_allowance_inflates_panels(self):
        sec = build_jacket_section(_sleeve_profile(), Phase2Config())
        base = flatten_section(sec, seam_allowance_mm=0.0)[0]
        with_seam = flatten_section(sec, seam_allowance_mm=20.0)[0]
        self.assertAlmostEqual(with_seam.width - base.width, 40.0, delta=1e-6)
        self.assertAlmostEqual(with_seam.height - base.height, 40.0, delta=1e-6)

    def test_flat_dxf_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            sec = build_jacket_section(_sleeve_profile(), Phase2Config())
            out = export_flat_panels_dxf(flatten_section(sec), str(Path(tmp) / "flat.dxf"))
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)


class TestThermalSizing(unittest.TestCase):
    def test_hot_pipe_selects_mineral_wool_and_cools(self):
        spec = thermal_report(operating_temp_c=300.0, part_od_mm=114.3)
        self.assertEqual(spec["material"], "mineral_wool")
        self.assertGreaterEqual(spec["recommended_thickness_mm"], 25.0)
        # steady-state surface temp must actually reach the target
        self.assertLessEqual(spec["computed_outer_surface_c"], 65.0 + 0.5)

    def test_cold_pipe_gets_min_elastomer(self):
        spec = thermal_report(operating_temp_c=40.0, part_od_mm=114.3)
        self.assertEqual(spec["material"], "elastomeric_foam")
        self.assertEqual(spec["recommended_thickness_mm"], 25.0)


class TestPhase2Extended(unittest.TestCase):
    def test_run_phase2_writes_step_dxf_flat_and_thermal(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = _write_job_artifacts(Path(tmp))
            report = run_phase2(str(job), Phase2Config(), thermal={"operating_temp_c": 300.0})
            self.assertEqual(report["status"], "done", report)
            self.assertTrue((job / "artifacts" / "jacket.step").exists())
            self.assertTrue((job / "artifacts" / "jacket_flat_panels.dxf").exists())
            self.assertTrue((job / "artifacts" / "thermal.json").exists())
            self.assertEqual(report["steps"]["flatten"]["ok"], True)
            self.assertEqual(report["steps"]["thermal"]["ok"], True)
            self.assertIn("material", report["steps"]["thermal"])

    def test_run_phase2_without_thermal_skips_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = _write_job_artifacts(Path(tmp))
            report = run_phase2(str(job), Phase2Config())
            self.assertEqual(report["status"], "done", report)
            self.assertNotIn("thermal", report["steps"])
            self.assertIn("flatten", report["steps"])
            self.assertTrue((job / "artifacts" / "flat_panels.json").exists())

    def test_run_phase2_flatten_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = _write_job_artifacts(Path(tmp))
            report = run_phase2_flatten(str(job), Phase2Config(), seam_allowance_mm=15.0)
            self.assertEqual(report["status"], "done", report)
            self.assertTrue((job / "artifacts" / "jacket_flat_panels.dxf").exists())
            self.assertEqual(report["steps"]["flatten"]["seam_allowance_mm"], 15.0)

    def test_phase2_on_elbow_end_to_end(self):
        """T1.2/T1.4: elbow scan -> unroll -> Phase 2 must yield STEP + DXF
        whose flat-panel dims match the unrolled arc (width ~ pi*OD_jacket,
        total height ~ Rc*span)."""
        from kjacket.pipeline import run_phase1
        from kjacket.config import Phase1Config
        import trimesh

        cfg2 = Phase2Config(clearance_mm=10.0, thickness_mm=2.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scan = tmp / "scan.ply"
            pts = _make_elbow(400, 57.15, 90)
            trimesh.Trimesh(vertices=pts, process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_elbow_p2",
                "expected_pipe_outer_diameter_mm": 114.3,
            }), encoding="utf-8")

            p1 = run_phase1(str(scan), str(meta), str(tmp / "job"), Phase1Config(min_points=10_000))
            self.assertEqual(p1["status"], "done", p1)
            self.assertEqual(p1["steps"]["classify"]["family"], "elbow")

            report = run_phase2(str(tmp / "job"), cfg2, thermal={"operating_temp_c": 300.0})
            self.assertEqual(report["status"], "done", report)
            job = tmp / "job"
            self.assertTrue((job / "artifacts" / "jacket.step").exists())
            self.assertTrue((job / "artifacts" / "jacket_flat_panels.dxf").exists())
            self.assertTrue((job / "artifacts" / "thermal.json").exists())
            self.assertTrue((job / "artifacts" / "gap_report.json").exists())
            self.assertEqual(report["steps"]["gap"]["status"], "pass", report)

            # true 3D curved elbow jacket (torus sector) must be present + exact
            self.assertEqual(report["steps"]["cad3d"]["ok"], True, report["steps"]["cad3d"])
            self.assertEqual(report["steps"]["cad3d"]["solid"], "torus_sector")
            self.assertTrue((job / "artifacts" / "jacket_3d.step").exists())
            dev = report["steps"]["cad3d"]["volume_deviation_frac"]
            self.assertLessEqual(abs(dev), 0.025, report["steps"]["cad3d"])

            # flat panels: width = circumference of jacket outer radius, total
            # height = arc length of the bend (Rc * theta_span).
            import json as _json
            profile = _json.loads((job / "processed" / "canonical_profile.json")
                                  .read_text(encoding="utf-8"))
            from kjacket.step6_cad import build_jacket_section
            from kjacket.step7_flatten import flatten_section
            section = build_jacket_section(profile, cfg2)
            panels = flatten_section(section, seam_allowance_mm=0.0)
            self.assertGreater(len(panels), 1)
            ro = 114.3 / 2.0 + cfg2.clearance_mm + cfg2.thickness_mm
            self.assertAlmostEqual(panels[0].width, 2 * np.pi * ro, delta=25.0)
            total_h = sum(p.height for p in panels)
            bend_r = p1["steps"]["classify"]["bend_radius_mm"]
            span_rad = np.radians(p1["steps"]["classify"]["arc_span_deg"])
            self.assertAlmostEqual(total_h, bend_r * span_rad, delta=30.0)


class TestElbowJacket3D(unittest.TestCase):
    """step6c: the true torus-sector curved elbow jacket (unit-by-unit 3D)."""

    def _params(self):
        from kjacket.step6c_cad3d import ElbowJacketParams
        return ElbowJacketParams(bend_radius_mm=400.0, tube_radius_mm=57.15,
                                 arc_span_deg=90.0, clearance_mm=10.0,
                                 thickness_mm=2.0)

    def test_expected_volume_formula(self):
        p = self._params()
        inner = p.inner_radius_mm          # 67.15
        outer = p.outer_radius_mm          # 69.15
        expected = math.pi / 2 * 400.0 * math.pi * (outer**2 - inner**2)
        self.assertAlmostEqual(p.expected_volume_mm3(), expected, delta=1e-6)

    def test_torus_sector_step_exports_with_exact_volume(self):
        import cadquery as cq
        from kjacket.step6c_cad3d import (_torus_sector_shape, export_elbow_jacket)
        p = self._params()
        shape = _torus_sector_shape(p.bend_radius_mm, p.outer_radius_mm,
                                    p.inner_radius_mm, p.arc_span_deg, cq)
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        self.assertAlmostEqual(props.Mass(), p.expected_volume_mm3(),
                               delta=p.expected_volume_mm3() * 0.005)
        with tempfile.TemporaryDirectory() as tmp:
            res = export_elbow_jacket(p, str(Path(tmp) / "elbow_3d.step"))
            self.assertTrue(Path(res["step_file"]).exists())
            self.assertGreater(res["step_bytes"], 0)
            self.assertLessEqual(abs(res["volume_deviation_frac"]), 0.01)

    def test_params_from_classification(self):
        from kjacket.step6c_cad3d import ElbowJacketParams
        p = ElbowJacketParams.from_classification(
            {"bend_radius_mm": 400.0, "tube_radius_mm": 57.15, "arc_span_deg": 90.0},
            Phase2Config(clearance_mm=10.0, thickness_mm=2.0))
        self.assertAlmostEqual(p.tube_radius_mm, 57.15)
        self.assertAlmostEqual(p.inner_radius_mm, 67.15)
        self.assertAlmostEqual(p.outer_radius_mm, 69.15)

    def test_missing_params_raise(self):
        from kjacket.step6c_cad3d import Cad3DError, ElbowJacketParams
        with self.assertRaises(Cad3DError):
            ElbowJacketParams.from_classification({"bend_radius_mm": 400.0},
                                                  Phase2Config())


class TestBomMerge(unittest.TestCase):
    """B2.2: material/thickness/thermal merge into STEP product + bom.json."""

    def test_bom_written_with_material_and_product_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = _write_job_artifacts(Path(tmp))
            report = run_phase2(str(job), Phase2Config(),
                                thermal={"operating_temp_c": 300.0})
            self.assertEqual(report["steps"]["bom"]["ok"], True,
                             report["steps"]["bom"])
            bom_path = job / "artifacts" / "bom.json"
            self.assertTrue(bom_path.exists())
            bom = json.loads(bom_path.read_text(encoding="utf-8"))
            self.assertEqual(bom["product"]["family"], "sleeve")
            self.assertEqual(bom["jacket"]["material"], "mineral_wool")
            self.assertEqual(bom["jacket"]["sheet_thickness_mm"], 2.0)
            self.assertIn("KJ-SLEEVE", bom["product"]["name"])
            # material is on the STEP product identity too
            step = (job / "artifacts" / "jacket.step").read_text(
                encoding="utf-8", errors="ignore")
            self.assertIn(bom["product"]["name"][:24], step)

    def test_elbow_bom_carries_3d_dimensions_and_material(self):
        from kjacket.step6c_cad3d import ElbowJacketParams
        from kjacket.step6d_bom import BomParts, build_bom
        cl = {"part_family": "elbow", "pipe_diameter_mm": 114.3,
              "detail": {"bend_radius_mm": 400.0, "tube_radius_mm": 57.15,
                         "arc_span_deg": 90.0, "arc_length_mm": 628.3}}
        profile = _sleeve_profile()
        config = Phase2Config(clearance_mm=10.0, thickness_mm=2.0)
        section = build_jacket_section(profile, config)
        params = ElbowJacketParams(bend_radius_mm=400.0, tube_radius_mm=57.15,
                                   arc_span_deg=90.0, clearance_mm=10.0,
                                   thickness_mm=2.0)
        cad3d = {"ok": True, "volume_mm3": params.expected_volume_mm3(),
                 "solid": "torus_sector"}
        bom = build_bom(BomParts(
            classification=cl, profile=profile,
            jacket={"jacket_outer_diameter_max_mm": 138.3}, section=section,
            config=config, cad3d=cad3d,
            thermal={"material": "mineral_wool"}))
        self.assertEqual(bom["product"]["geometry"], "torus_sector")
        self.assertEqual(bom["part"]["bend_radius_mm"], 400.0)
        self.assertEqual(bom["part"]["arc_span_deg"], 90.0)
        self.assertIn("R400", bom["product"]["name"])
        self.assertIn("MINERALWOOL", bom["product"]["name"])


class TestReducerDetect(unittest.TestCase):
    """step3c: the cone (reducer) measurement unit — OD ends + length."""

    def test_clean_cone_recovers_ods_and_length(self):
        from kjacket.step3c_reducer import detect_reducer
        pts = _make_reducer(168.0, 114.3, 300.0)
        red = detect_reducer(pts)
        self.assertIsNotNone(red, "cone cloud must be flagged as reducer")
        self.assertAlmostEqual(red["od_inlet_mm"], 168.0, delta=3.0)
        self.assertAlmostEqual(red["od_outlet_mm"], 114.3, delta=3.0)
        self.assertAlmostEqual(red["reducer_length_mm"], 300.0, delta=6.0)
        self.assertGreaterEqual(red["confidence"], 0.6)
        self.assertGreater(red["cone_half_angle_deg"], 0.0)

    def test_cone_with_end_stubs_still_recovered(self):
        from kjacket.step3c_reducer import detect_reducer
        pts = _make_reducer_stubs(219.1, 168.3, 400.0)
        red = detect_reducer(pts)
        self.assertIsNotNone(red)
        self.assertAlmostEqual(red["od_inlet_mm"], 219.1, delta=4.0)
        self.assertAlmostEqual(red["od_outlet_mm"], 168.3, delta=4.0)

    def test_straight_sleeve_is_not_reducer(self):
        from kjacket.step3c_reducer import detect_reducer
        pts = _make_sleeve(114.3, 400.0)
        self.assertIsNone(detect_reducer(pts))

    def test_elastic_flange_disc_is_not_reducer(self):
        from kjacket.step3c_reducer import detect_reducer
        rng = np.random.default_rng(2)
        n = 40_000
        z = rng.uniform(-18.0, 18.0, n)
        r = 170.0 + rng.normal(0, 0.8, n)
        th = rng.uniform(0, 2 * np.pi, n)
        pts = np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)
        self.assertIsNone(detect_reducer(pts))


class TestReducerJacket3D(unittest.TestCase):
    """step6c: conical-shell jacket (unit #2) — exact frustum volume."""

    def _params(self):
        from kjacket.step6c_cad3d import ReducerJacketParams
        return ReducerJacketParams(od_inlet_mm=168.0, od_outlet_mm=114.3,
                                   length_mm=300.0, clearance_mm=10.0,
                                   thickness_mm=2.0)

    def test_expected_volume_formula(self):
        p = self._params()
        def frustum(r1, r2):
            return (math.pi * p.length_mm / 3.0) * (r1**2 + r1 * r2 + r2**2)
        expected = frustum(p.outer_radius_inlet_mm, p.outer_radius_outlet_mm) - \
            frustum(p.inner_radius_inlet_mm, p.inner_radius_outlet_mm)
        self.assertAlmostEqual(p.expected_volume_mm3(), expected, delta=1e-6)

    def test_cone_shell_step_exports_with_exact_volume(self):
        from kjacket.step6c_cad3d import build_reducer_jacket, export_reducer_jacket
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        p = self._params()
        shape = build_reducer_jacket(p)
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape.wrapped, props)
        self.assertAlmostEqual(props.Mass(), p.expected_volume_mm3(),
                               delta=p.expected_volume_mm3() * 0.005)
        with tempfile.TemporaryDirectory() as tmp:
            res = export_reducer_jacket(p, str(Path(tmp) / "reducer_3d.step"))
            self.assertTrue(Path(res["step_file"]).exists())
            self.assertGreater(res["step_bytes"], 0)
            self.assertLessEqual(abs(res["volume_deviation_frac"]), 0.01)
            self.assertEqual(res["solid"], "cone_shell")

    def test_params_from_classification(self):
        from kjacket.step6c_cad3d import ReducerJacketParams
        p = ReducerJacketParams.from_classification(
            {"od_inlet_mm": 168.0, "od_outlet_mm": 114.3,
             "reducer_length_mm": 300.0},
            Phase2Config(clearance_mm=10.0, thickness_mm=2.0))
        self.assertAlmostEqual(p.od_inlet_mm, 168.0)
        self.assertAlmostEqual(p.inner_radius_inlet_mm, 94.0)   # 84 + 10
        self.assertAlmostEqual(p.outer_radius_outlet_mm, 69.15)  # 57.15 + 10 + 2

    def test_missing_params_raise(self):
        from kjacket.step6c_cad3d import Cad3DError, ReducerJacketParams
        with self.assertRaises(Cad3DError):
            ReducerJacketParams.from_classification({"od_inlet_mm": 168.0},
                                                    Phase2Config())


class TestReducerEndToEnd(unittest.TestCase):
    """T1.6/T1.7-style: reducer scan -> family reducer -> 3D cone jacket + BOM."""

    def test_phase1_to_phase2_reducer_cone_jacket(self):
        from kjacket.config import Phase1Config
        import trimesh

        cfg2 = Phase2Config(clearance_mm=10.0, thickness_mm=2.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scan = tmp / "scan.ply"
            pts = _make_reducer(168.0, 114.3, 300.0)
            trimesh.Trimesh(vertices=pts, process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_reducer_p2",
                "expected_pipe_outer_diameter_mm": 168.0,
            }), encoding="utf-8")

            p1 = run_phase1(str(scan), str(meta), str(tmp / "job"),
                            Phase1Config(min_points=10_000))
            self.assertEqual(p1["status"], "done", p1)
            self.assertEqual(p1["steps"]["classify"]["family"], "reducer",
                             p1["steps"]["classify"])

            report = run_phase2(str(tmp / "job"), cfg2, thermal={"operating_temp_c": 300.0})
            self.assertEqual(report["status"], "done", report)
            job = tmp / "job"
            self.assertTrue((job / "artifacts" / "jacket_3d.step").exists())
            self.assertEqual(report["steps"]["cad3d"]["ok"], True,
                             report["steps"]["cad3d"])
            self.assertEqual(report["steps"]["cad3d"]["solid"], "cone_shell")
            dev = report["steps"]["cad3d"]["volume_deviation_frac"]
            self.assertLessEqual(abs(dev), 0.01, report["steps"]["cad3d"])

            self.assertEqual(report["steps"]["bom"]["ok"], True, report["steps"]["bom"])
            bom = json.loads((job / "artifacts" / "bom.json").read_text(encoding="utf-8"))
            self.assertEqual(bom["product"]["family"], "reducer")
            self.assertEqual(bom["product"]["geometry"], "cone_shell")
            self.assertIn("REDUCER", bom["product"]["name"])
            self.assertIn("OUT", bom["product"]["name"])  # e.g. OD167.5-OUT115.0
            self.assertIn("MINERALWOOL", bom["product"]["name"])
            self.assertAlmostEqual(bom["part"]["od_inlet_mm"], 168.0, delta=3.0)
            self.assertAlmostEqual(bom["part"]["od_outlet_mm"], 114.3, delta=3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)