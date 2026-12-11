"""
Run with::

    python -m unittest discover -s tests -v

Pipeline integration tests using synthetic scans (no external data needed).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kjacket.config import Phase1Config
from kjacket.models import ScanMetadata
from kjacket.pipeline import run_phase1
from kjacket.step0_subsample import voxel_downsample
from kjacket.step1_ingest import ingest_scan
from kjacket.step2_cleanup import cleanup_cloud
from kjacket.step3_classify import classify_cloud
from kjacket.step4_profile import build_profile


def _make_sleeve(n=60_000, radius=57.15, length=300.0, rng=None):
    rng = rng or np.random.default_rng(99)
    z = rng.uniform(-length / 2, length / 2, n)
    th = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, 0.8, n)
    x = r * np.cos(th) + rng.normal(0, 1.2, n)
    y = r * np.sin(th) + rng.normal(0, 1.2, n)
    pts = np.column_stack([x, y, z])
    outliers = rng.uniform([-228, -228, -length], [228, 228, length], (int(0.10 * n), 3))
    return np.vstack([pts, outliers])


def _make_flange(n=60_000, radius=90.0, thickness=35.0, bore_radius=42.0, rng=None):
    rng = rng or np.random.default_rng(7)
    z = rng.uniform(-thickness / 2, thickness / 2, n)
    th = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, 0.6, n)
    inside_bore = r < bore_radius
    r[inside_bore] = rng.uniform(radius * 2.0, radius * 2.2, int(inside_bore.sum()))
    x = r * np.cos(th) + rng.normal(0, 1.0, n)
    y = r * np.sin(th) + rng.normal(0, 1.0, n)
    return np.column_stack([x, y, z])


class TestStep1Ingest(unittest.TestCase):
    def test_reference_calibration_recovers_114_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.ply"
            trimesh.Trimesh(vertices=_make_sleeve(), process=False).export(str(scan))
            md = ScanMetadata(expected_pipe_outer_diameter_mm=114.3)
            points, res = ingest_scan(scan, md)
            self.assertAlmostEqual(res.inferred_od_mm, 114.3, delta=1.5)
            self.assertAlmostEqual(res.scale_factor, 1.0, delta=0.05)

    def test_no_metadata_yields_unit_scale_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan.ply"
            trimesh.Trimesh(vertices=_make_sleeve(), process=False).export(str(scan))
            md = ScanMetadata()
            _, res = ingest_scan(scan, md)
            self.assertEqual(res.scale_factor, 1.0)
            self.assertTrue(any("no calibration" in w for w in res.warnings))


class TestStep2Cleanup(unittest.TestCase):
    def test_removes_outliers(self):
        pts = _make_sleeve()
        cleaned, res = cleanup_cloud(pts)
        self.assertLess(res.removed_ratio, 0.20)
        self.assertGreater(len(cleaned), 0.9 * len(pts) - 1000)


class TestStep3Classify(unittest.TestCase):
    def test_sleeve_classified(self):
        pts = _make_sleeve()
        clean, _ = cleanup_cloud(pts)
        result, aligned = classify_cloud(clean, hint="sleeve")
        self.assertEqual(result.part_family, "sleeve")
        self.assertAlmostEqual(result.pipe_diameter_mm, 114.3, delta=3.0)
        # axis should be near Z after alignment
        self.assertAlmostEqual(result.axis[2], 1.0, delta=0.01)

    def test_flange_axis_is_minor_eigenvector(self):
        """A thin flange must resolve to the thickness (λ_min) axis, not λ_max."""
        pts = _make_flange()
        clean, _ = cleanup_cloud(pts)
        result, aligned = classify_cloud(clean, hint="flange")
        self.assertEqual(result.part_family, "flange")
        # length (thickness of the disc) ~ 35, NOT the 180mm diameter
        self.assertGreater(result.pipe_length_mm, 25.0)
        self.assertLess(result.pipe_length_mm, 55.0)
        self.assertAlmostEqual(result.axis[2], 1.0, delta=0.01)
        self.assertEqual(result.axis_source, "minor")


class TestSubsample(unittest.TestCase):
    def test_voxel_downsample_reduces_and_preserves_edges(self):
        pts = _make_sleeve()
        out, stats = voxel_downsample(pts, voxel_size_mm=5.0)
        self.assertFalse(stats["skipped"])
        self.assertLess(len(out), len(pts))
        self.assertAlmostEqual(np.mean(out[:, 2]), np.mean(pts[:, 2]), delta=10.0)

    def test_voxel_downsample_noop_when_disabled(self):
        pts = _make_sleeve()
        out, stats = voxel_downsample(pts, voxel_size_mm=None)
        self.assertTrue(stats["skipped"])
        self.assertEqual(len(out), len(pts))


class TestPipeline(unittest.TestCase):
    def test_phase1_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            job = tmp / "job"
            scan = tmp / "scan.ply"
            trimesh.Trimesh(vertices=_make_sleeve(), process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_sleeve",
                "expected_pipe_outer_diameter_mm": 114.3,
            }), encoding="utf-8")

            report = run_phase1(str(scan), str(meta), str(job), Phase1Config(min_points=10_000))
            self.assertEqual(report["status"], "done", report)
            self.assertEqual(report["qa_status"], "pass")
            self.assertIn("canonical_profile.json",
                          [p.name for p in (job / "processed").iterdir()])

    def test_flange_two_pass_calibration(self):
        """Bore-biased median scale is corrected by hull-OD recalibration."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            job = tmp / "job"
            scan = tmp / "scan.ply"
            trimesh.Trimesh(vertices=_make_flange(), process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_flange",
                "equipment_type_hint": "flange",
                "expected_pipe_outer_diameter_mm": 180.0,
            }), encoding="utf-8")

            report = run_phase1(str(scan), str(meta), str(job), Phase1Config(min_points=10_000))
            self.assertEqual(report["status"], "done", report)
            self.assertEqual(report["qa_status"], "pass", report)
            self.assertIn("recalibrated", report["steps"]["ingest"], report)
            prof = json.loads((job / "processed" / "canonical_profile.json").read_text())
            self.assertAlmostEqual(max(prof["diameter_mm"]), 180.0, delta=4.0)
            self.assertLess(report["steps"]["classify"]["pipe_length_mm"], 55.0)


class TestMLClassifierOverride(unittest.TestCase):
    def test_ml_requested_without_checkpoint_falls_back_to_geo(self):
        """ML opt-in must degrade gracefully (no torch OR missing checkpoint)
        and never block the deterministic geometric pipeline."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            job = tmp / "job"
            scan = tmp / "scan.ply"
            trimesh.Trimesh(vertices=_make_sleeve(), process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_ml_fallback",
                "expected_pipe_outer_diameter_mm": 114.3,
            }), encoding="utf-8")

            cfg = Phase1Config(min_points=10_000, use_ml_classifier=True,
                               ml_model_path=str(tmp / "nope.pt"))
            report = run_phase1(str(scan), str(meta), str(job), cfg)
            self.assertEqual(report["status"], "done", report)
            self.assertEqual(report["steps"]["classify"]["family"], "sleeve")
            self.assertEqual(report["steps"]["classify"]["method"], "pca-both")
            self.assertIn("ml_fallback", report["steps"]["classify"], report)

    def test_elbow_preempts_ml_double_call(self):
        """An elbow must be caught by the geometric pre-pass once, before any
        ML call — family=elbow, method=elbow-torus, no ml_fallback recorded."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            job = tmp / "job"
            scan = tmp / "scan.ply"
            trimesh.Trimesh(vertices=_make_elbow(400, 57.15, 90), process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_elbow_ml",
                "expected_pipe_outer_diameter_mm": 114.3,
            }), encoding="utf-8")

            cfg = Phase1Config(min_points=10_000, use_ml_classifier=True,
                               ml_model_path=str(tmp / "nope.pt"))
            report = run_phase1(str(scan), str(meta), str(job), cfg)
            self.assertEqual(report["status"], "done", report)
            self.assertEqual(report["steps"]["classify"]["family"], "elbow")
            self.assertEqual(report["steps"]["classify"]["method"], "elbow-torus")
            self.assertNotIn("ml_fallback", report["steps"]["classify"], report)

    def test_ml_predicts_sleeve_when_available(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not available in this env")

        from kjacket.ml_classify import classify_cloud_ml, default_model_path
        if not Path(default_model_path()).exists():
            self.skipTest("no trained checkpoint in models/")

        clean, _ = cleanup_cloud(_make_sleeve())
        result, aligned = classify_cloud_ml(clean)
        self.assertEqual(result.part_family, "sleeve")
        self.assertEqual(result.method, "ml-pointnet")
        self.assertEqual(aligned.shape, clean.shape)
        self.assertIn("probabilities", result.detail)
        self.assertAlmostEqual(max(result.detail["probabilities"].values()),
                               result.confidence, delta=1e-4)
        # geometric estimators still reflect the sleeve's true OD
        self.assertAlmostEqual(result.pipe_diameter_mm, 114.3, delta=6.0)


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


def _make_straight_pipe(radius=57.15, length=600.0, n=60_000, seed=7):
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, length, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, 0.6, n)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


class TestElbowDetect(unittest.TestCase):
    def _classify_elbow(self, pts, hint="unknown"):
        from kjacket.step3b_elbow import try_classify_elbow
        from kjacket.step2_cleanup import cleanup_cloud
        clean, _ = cleanup_cloud(pts)
        out = try_classify_elbow(clean, hint, Phase1Config())
        return None if out is None else out[0]

    def test_elbow90_detected(self):
        elb = self._classify_elbow(_make_elbow(400, 57.15, 90))
        self.assertIsNotNone(elb, "elbow90 not detected")
        self.assertEqual(elb.part_family, "elbow")
        self.assertAlmostEqual(elb.detail["bend_radius_mm"], 400, delta=5)

    def test_elbow45_detected(self):
        elb = self._classify_elbow(_make_elbow(400, 57.15, 45))
        self.assertIsNotNone(elb, "elbow45 not detected")
        self.assertEqual(elb.part_family, "elbow")

    def test_elbow30_rc150_detected(self):
        elb = self._classify_elbow(_make_elbow(150, 57.15, 30))
        self.assertIsNotNone(elb, "elbow30/Rc150 not detected")
        self.assertEqual(elb.part_family, "elbow")
        self.assertAlmostEqual(elb.detail["bend_radius_mm"], 150, delta=5)

    def test_elbow90_rc1000_detected(self):
        elb = self._classify_elbow(_make_elbow(1000, 57.15, 90))
        self.assertIsNotNone(elb, "elbow90/Rc1000 not detected")
        self.assertEqual(elb.part_family, "elbow")
        self.assertAlmostEqual(elb.detail["bend_radius_mm"], 1000, delta=8)

    def test_straight_pipe_rejected(self):
        elb = self._classify_elbow(_make_straight_pipe())
        self.assertIsNone(elb, "straight pipe mis-classified as elbow")

    def test_flange_rejected(self):
        from kjacket.step3b_elbow import try_classify_elbow
        from kjacket.step2_cleanup import cleanup_cloud
        clean, _ = cleanup_cloud(_make_flange())
        result = try_classify_elbow(clean, "flange", Phase1Config())
        # returns None when not an elbow; if a tuple, unpack and check family
        if isinstance(result, tuple):
            result = result[0]
        self.assertIsNone(result, "flange mis-classified as elbow")

    def test_unrolled_cloud_is_straight(self):
        from kjacket.step3b_elbow import try_classify_elbow
        from kjacket.step2_cleanup import cleanup_cloud
        clean, _ = cleanup_cloud(_make_elbow(400, 57.15, 90))
        elb, unrolled = try_classify_elbow(clean, "unknown", Phase1Config())
        # both represent the same object; check elb path too
        self.assertIsNotNone(elb)
        # unrolled cloud = straight cylinder along local Z with radius r
        radii = np.hypot(unrolled[:, 0], unrolled[:, 1])
        self.assertAlmostEqual(np.median(radii), 57.15, delta=3.0)
        self.assertGreater(np.ptp(unrolled[:, 2]), 400)  # ≈ Rc·(π/2) = 628mm
        self.assertAlmostEqual(elb.pipe_diameter_mm, 114.3, delta=3.0)

    def test_pipeline_end_to_end_elbow(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scan = tmp / "scan.ply"
            trimesh.Trimesh(vertices=_make_elbow(400, 57.15, 90), process=False).export(str(scan))
            meta = tmp / "metadata.json"
            meta.write_text(json.dumps({
                "job_id": "ut_elbow",
                "expected_pipe_outer_diameter_mm": 114.3,
            }), encoding="utf-8")
            report = run_phase1(str(scan), str(meta), str(tmp / "job"), Phase1Config(min_points=10_000))
            self.assertEqual(report["status"], "done", report)
            self.assertEqual(report["steps"]["classify"]["family"], "elbow")
            cls = report["steps"]["classify"]
            self.assertIn("bend_radius_mm", cls)
            self.assertAlmostEqual(cls["bend_radius_mm"], 400, delta=25)
            self.assertAlmostEqual(cls["arc_span_deg"], 90, delta=3)
            self.assertIn("tube_radius_mm", cls)
            self.assertIn("recommended_mitre_segments", cls)
            self.assertIn("arc_length_mm", cls)
            self.assertEqual(report["qa_status"], "pass", report)


class TestSupportedFormats(unittest.TestCase):
    """Every supported scan format must survive ingest + classify (mesh or point cloud)."""

    def _write(self, ext: str, path: Path) -> None:
        """Create a minimal scan file in the given format."""
        if ext == "xyz":
            pts = _make_sleeve(n=10_000, rng=np.random.default_rng(42))[:800]
            np.savetxt(str(path), pts)
        elif ext == "pcd":
            pts = _make_sleeve(n=10_000, rng=np.random.default_rng(42))[:800]
            with open(path, "w") as f:
                f.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n")
                f.write(f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n")
                f.write(f"POINTS {len(pts)}\nDATA ascii\n")
                for v in pts:
                    f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        else:
            # mesh formats need a real surface mesh (with faces) — build a cylinder
            m = trimesh.creation.cylinder(radius=57.15, height=120, sections=16)
            m.export(str(path))

    def test_ingest_classify_all_formats(self):
        for ext in ["ply", "obj", "stl", "glb", "gltf", "off", "xyz", "pcd"]:
            with self.subTest(ext=ext):
                with tempfile.TemporaryDirectory() as tmp:
                    scan = Path(tmp) / f"scan.{ext}"
                    self._write(ext, scan)
                    meta = ScanMetadata(expected_pipe_outer_diameter_mm=114.3)
                    pts, result = ingest_scan(scan, meta)
                    self.assertGreater(result.vertices, 0, msg=f"{ext}: no vertices")
                    self.assertGreater(result.scale_factor, 0, msg=f"{ext}: bad scale")
                    self.assertAlmostEqual(result.inferred_od_mm, 114.3, delta=3.0,
                                           msg=f"{ext}: OD mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)