"""Unit tests for the final power-iteration SVD in src/methods.py.

Each test checks one of the identities derived in the report:
Q1 Gram matrix, Q2 orthonormal vectors, Q3 rank-one expansion,
Q4 energy, Q5 truncation error and storage.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from methods import (  # noqa: E402
    my_deflate,
    my_gram_matrix,
    my_power_iteration,
    my_reconstruct,
    my_svd_power,
)

TOL = 1e-8


def random_matrix(shape, seed=5020):
    return np.random.default_rng(seed).standard_normal(shape)


class TestGramMatrix(unittest.TestCase):
    """Q1: A^T A is symmetric positive semidefinite."""

    def test_symmetric_and_psd(self):
        A = random_matrix((30, 12))
        G = my_gram_matrix(A)
        self.assertEqual(G.shape, (12, 12))
        np.testing.assert_allclose(G, G.T, atol=TOL)
        self.assertGreaterEqual(np.linalg.eigvalsh(G).min(), -TOL)


class TestPowerIteration(unittest.TestCase):

    def test_finds_dominant_eigenpair(self):
        G = np.diag([9.0, 4.0, 1.0])
        eigenvalue, v, _ = my_power_iteration(G, np.ones(3))
        self.assertAlmostEqual(eigenvalue, 9.0, places=10)
        self.assertAlmostEqual(abs(v[0]), 1.0, places=10)

    def test_zero_start_vector_rejected(self):
        with self.assertRaises(ValueError):
            my_power_iteration(np.eye(3), np.zeros(3))

    def test_deflation_removes_component(self):
        G = np.diag([9.0, 4.0, 1.0])
        eigenvalue, v, _ = my_power_iteration(G, np.ones(3))
        next_value, _, _ = my_power_iteration(my_deflate(G, eigenvalue, v), np.ones(3))
        self.assertAlmostEqual(next_value, 4.0, places=8)


class TestSVD(unittest.TestCase):

    def test_worked_example(self):
        """The assigned 2 x 2 matrix: sigma = 3*sqrt(5), sqrt(5); error = 5."""
        A = np.array([[3.0, 0.0], [4.0, 5.0]])
        sigma, U, V = my_svd_power(A, k=2)
        np.testing.assert_allclose(sigma, [3 * np.sqrt(5), np.sqrt(5)], atol=TOL)
        A1 = my_reconstruct(U, sigma, V, 1)
        np.testing.assert_allclose(np.abs(A1), [[1.5, 1.5], [4.5, 4.5]], atol=TOL)
        self.assertAlmostEqual(np.sum((A - A1) ** 2), 5.0, places=8)

    def test_matches_numpy_singular_values(self):
        for shape in [(40, 15), (15, 40)]:
            with self.subTest(shape=shape):
                A = random_matrix(shape)
                k = min(shape)
                sigma, _, _ = my_svd_power(A, k=k)
                reference = np.linalg.svd(A, compute_uv=False)
                np.testing.assert_allclose(sigma, reference[:k], rtol=1e-7)

    def test_singular_values_descending(self):
        sigma, _, _ = my_svd_power(random_matrix((25, 10)), k=10)
        self.assertTrue(np.all(np.diff(sigma) <= TOL))

    def test_orthonormal_vectors(self):
        """Q2: U^T U = I and V^T V = I."""
        A = random_matrix((30, 12))
        _, U, V = my_svd_power(A, k=6)
        np.testing.assert_allclose(U.T @ U, np.eye(6), atol=TOL)
        np.testing.assert_allclose(V.T @ V, np.eye(6), atol=TOL)

    def test_full_rank_expansion_recovers_matrix(self):
        """Q3: the sum of all rank-one layers equals A."""
        A = random_matrix((20, 8))
        sigma, U, V = my_svd_power(A, k=8)
        layers = sum(sigma[i] * np.outer(U[:, i], V[:, i]) for i in range(8))
        np.testing.assert_allclose(layers, A, atol=TOL)

    def test_energy_equals_sum_of_squared_singular_values(self):
        """Q4: ||A||_F^2 = sum sigma_i^2."""
        A = random_matrix((20, 8))
        sigma, _, _ = my_svd_power(A, k=8)
        self.assertAlmostEqual(np.sum(A ** 2), np.sum(sigma ** 2), places=8)

    def test_truncation_error_equals_discarded_energy(self):
        """Q5: ||A - A_k||_F^2 = sum_{i>k} sigma_i^2 for every k."""
        A = random_matrix((24, 10))
        sigma, U, V = my_svd_power(A, k=10)
        for k in range(1, 11):
            with self.subTest(k=k):
                error = np.sum((A - my_reconstruct(U, sigma, V, k)) ** 2)
                self.assertAlmostEqual(error, np.sum(sigma[k:] ** 2), places=8)

    def test_energy_never_decreases_with_rank(self):
        A = random_matrix((24, 10))
        sigma, U, V = my_svd_power(A, k=10)
        errors = [np.sum((A - my_reconstruct(U, sigma, V, k)) ** 2) for k in range(1, 11)]
        self.assertTrue(np.all(np.diff(errors) <= TOL))

    def test_same_seed_same_answer(self):
        A = random_matrix((20, 8))
        first = my_svd_power(A, k=3, seed=7)
        second = my_svd_power(A, k=3, seed=7)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)


class TestInvalidInput(unittest.TestCase):

    def test_rank_out_of_range(self):
        A = random_matrix((6, 4))
        for k in (0, 5, -1):
            with self.subTest(k=k), self.assertRaises(ValueError):
                my_svd_power(A, k=k)

    def test_non_integer_rank(self):
        with self.assertRaises(ValueError):
            my_svd_power(random_matrix((6, 4)), k=2.0)

    def test_rank_beyond_numerical_rank(self):
        """A rank-2 matrix cannot give a third positive singular value."""
        rng = np.random.default_rng(1)
        A = rng.standard_normal((8, 2)) @ rng.standard_normal((2, 6))
        with self.assertRaises(ValueError):
            my_svd_power(A, k=3)

    def test_nonfinite_matrix(self):
        A = random_matrix((4, 3))
        A[0, 0] = np.nan
        with self.assertRaises(ValueError):
            my_svd_power(A, k=1)


class TestStorage(unittest.TestCase):
    """Q5: the factors need k(m + n + 1) scalars."""

    def test_factor_sizes(self):
        m, n, k = 30, 12, 4
        sigma, U, V = my_svd_power(random_matrix((m, n)), k=k)
        self.assertEqual(U.size + sigma.size + V.size, k * (m + n + 1))

    def test_grace_hopper_numbers(self):
        m, n, k = 600, 512, 15
        self.assertEqual(k * (m + n + 1), 16_695)
        self.assertAlmostEqual(m * n / (k * (m + n + 1)), 18.40, places=2)
        self.assertLess(276 * (m + n + 1), m * n)   # last rank that saves space
        self.assertGreater(277 * (m + n + 1), m * n)


if __name__ == "__main__":
    unittest.main()
