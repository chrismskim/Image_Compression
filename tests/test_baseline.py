"""Unit tests for the downsampling baseline in src/baseline.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline import downsample_baseline, downsample_grid, quality_scores  # noqa: E402


class TestBaseline(unittest.TestCase):

    def test_grid_fits_budget_and_image(self):
        for m, n, k in [(600, 512, 5), (600, 512, 15), (128, 128, 50), (128, 128, 1)]:
            with self.subTest(m=m, n=n, k=k):
                budget = k * (m + n + 1)
                rows, cols = downsample_grid(m, n, budget)
                self.assertLessEqual(rows * cols, budget)
                self.assertLessEqual(rows, m)
                self.assertLessEqual(cols, n)

    def test_grace_hopper_grid(self):
        self.assertEqual(downsample_grid(600, 512, 16_695), (139, 120))

    def test_restored_image_has_original_shape(self):
        A = np.random.default_rng(0).random((60, 40))
        restored, stored, grid = downsample_baseline(A, 300)
        self.assertEqual(restored.shape, A.shape)
        self.assertEqual(stored, grid[0] * grid[1])

    def test_perfect_reconstruction_scores(self):
        A = np.random.default_rng(1).random((32, 32))
        scores = quality_scores(A, A)
        self.assertAlmostEqual(scores["relative_error"], 0.0)
        self.assertAlmostEqual(scores["ssim"], 1.0)
        self.assertTrue(np.isinf(scores["psnr"]))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            downsample_grid(10, 10, 0)


if __name__ == "__main__":
    unittest.main()
