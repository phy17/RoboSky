"""Tests for the support probe, statistics helpers, RGB homography and sweep planner."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from robosky import (  # noqa: E402
    ZeroFailureSupportProbe,
    apply_homography,
    conformal_quantile,
    delong_paired_test,
    expected_cost,
    fit_homography_ransac,
    holm_bonferroni,
    mcnemar_exact_p,
    single_pass_motor_commitment,
)
from robosky.sweep_planner import plan_contact_sweep  # noqa: E402


class ProbeTest(unittest.TestCase):
    def test_flags_far_features_and_both_motor_tails(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 1, (200, 16)) + 5.0
        m1 = rng.normal(1.0, 0.1, 200)
        probe = ZeroFailureSupportProbe(k_neighbors=5)
        probe.fit(ref, m1)
        q = np.vstack([ref[:3], -ref[:1]])
        out = probe.score(q, np.array([1.0, 0.2, 2.0, 1.0]))
        self.assertFalse(out["ood"][0])
        self.assertTrue(out["m1_freeze"][1])
        self.assertTrue(out["m1_thrash"][2])
        self.assertTrue(out["vlm_ood"][3])

    def test_motor_commitment_is_path_length(self):
        a = np.zeros((1, 4, 2))
        a[0, :, 0] = [0, 1, 2, 3]
        self.assertAlmostEqual(float(single_pass_motor_commitment(a, horizon=4, arm_dims=2)[0]), 3.0)

    def test_conformal_quantile_is_conservative(self):
        v = np.arange(1, 21, dtype=float)
        self.assertGreaterEqual(conformal_quantile(v, 0.95), np.quantile(v, 0.95))


class StatsTest(unittest.TestCase):
    def test_delong_identical_scores(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        s = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
        diff, _z, p = delong_paired_test(y, s, s)
        self.assertEqual(diff, 0.0)
        self.assertEqual(p, 1.0)

    def test_mcnemar_and_holm(self):
        self.assertEqual(mcnemar_exact_p(np.array([1, 0]), np.array([1, 0])), 1.0)
        self.assertLess(mcnemar_exact_p(np.zeros(12), np.ones(12)), 0.001)
        adj = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertTrue(np.all(adj >= np.array([0.01, 0.04, 0.03])))

    def test_expected_cost(self):
        self.assertAlmostEqual(expected_cost(0.5, 10.0, 60.0), 40.0)


class HomographyTest(unittest.TestCase):
    def test_recovers_known_mapping(self):
        H = np.array([[0.002, 0.0001, -0.3], [0.0, -0.0021, 0.5], [0.0, 0.00001, 1.0]])
        rng = np.random.default_rng(1)
        uv = rng.uniform(0, 320, (40, 2))
        xy = apply_homography(H, uv)
        H_fit, inl = fit_homography_ransac(uv, xy, n_iter=200)
        self.assertTrue(inl.all())
        np.testing.assert_allclose(apply_homography(H_fit, uv), xy, atol=1e-6)


class SweepPlannerTest(unittest.TestCase):
    def test_plans_toward_region_centre(self):
        plan = plan_contact_sweep(
            xy_obj=np.array([0.35, -0.25]), region_mid=np.array([0.0, -0.15]), table_z=0.0,
            left_base_xy=np.array([-0.3, -0.5]), right_base_xy=np.array([0.3, -0.5]),
        )
        self.assertIsNotNone(plan)
        self.assertIn(plan.arm, ("left", "right"))
        self.assertLess(np.linalg.norm(plan.xy_end - np.array([0.0, -0.15])), np.linalg.norm(np.array([0.35, -0.25]) - np.array([0.0, -0.15])))
        self.assertIsNone(plan_contact_sweep(np.array([0.0, 0.0]), np.array([0.01, 0.0]), 0.0, np.array([-0.3, -0.5]), np.array([0.3, -0.5])))


if __name__ == "__main__":
    unittest.main()
