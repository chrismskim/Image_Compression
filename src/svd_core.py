"""Iteration 2 reference SVD built from a symmetric eigendecomposition.

It uses numpy.linalg.eigh on the Gram matrix (Q1-Q2 in the report) and does
not call numpy.linalg.svd. The final project uses the power-iteration SVD in
methods.py; this module is kept for the Iteration 2 results and tests.
"""

import numpy as np


def _numerical_rank(singular_values, m, n, tol):
    """Number of singular values above the tolerance."""
    if not singular_values.size:
        return 0
    if tol is None:
        tol = max(m, n) * np.finfo(float).eps * singular_values[0]
    return int(np.sum(singular_values > tol))


def _sorted_eigh(G):
    """Eigenpairs of a symmetric matrix G, largest eigenvalue first."""
    eigenvalues, vectors = np.linalg.eigh(G)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], vectors[:, order]


def svd_from_scratch(A, tol=None):
    """Reduced SVD A = U diag(s) Vt.

    Args:
        A: real matrix, shape (m, n).
        tol: singular values at or below tol are treated as zero.

    Returns:
        U (m, r), s (r,) in descending order, Vt (r, n), where r is the
        numerical rank.
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    # Work with the smaller Gram matrix for numerical efficiency.
    if m >= n:
        eigenvalues, V = _sorted_eigh(A.T @ A)          # A^T A v = sigma^2 v
        singular_values = np.sqrt(np.clip(eigenvalues, 0, None))
        r = _numerical_rank(singular_values, m, n, tol)
        s, V = singular_values[:r], V[:, :r]
        U = (A @ V) / s                                 # u_i = A v_i / sigma_i
    else:
        eigenvalues, U = _sorted_eigh(A @ A.T)          # A A^T u = sigma^2 u
        singular_values = np.sqrt(np.clip(eigenvalues, 0, None))
        r = _numerical_rank(singular_values, m, n, tol)
        s, U = singular_values[:r], U[:, :r]
        V = (A.T @ U) / s                               # v_i = A^T u_i / sigma_i
    return U, s, V.T


def reconstruct(U, s, Vt, k):
    """Rank-k reconstruction A_k = U_k diag(s_k) Vt_k, shape (m, n)."""
    if not 0 <= k <= len(s):
        raise ValueError("k must be in [0, rank]")
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def metrics(A, Ak, s, k):
    """Error, storage and energy for a rank-k reconstruction (Q4-Q5).

    Returns a dict with the squared Frobenius error, the discarded energy
    sum_{i>k} sigma_i^2, the k(m + n + 1) storage count, the compression
    ratio mn / k(m + n + 1) and the retained energy percentage.
    """
    m, n = A.shape
    squared_error = float(np.sum((A - Ak) ** 2))
    tail_energy = float(np.sum(s[k:] ** 2))
    original = m * n
    stored = k * (m + n + 1)
    total_energy = float(np.sum(s ** 2))
    return {
        "rank": k,
        "sq_error": squared_error,
        "tail_energy": tail_energy,
        "fro_error": np.sqrt(squared_error),
        "stored_scalars": stored,
        "compression_ratio": original / stored if stored else float("inf"),
        "energy_percent": (100 * float(np.sum(s[:k] ** 2)) / total_energy
                           if total_energy > 0 else 0),
    }
