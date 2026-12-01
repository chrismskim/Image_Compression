"""Truncated SVD from scratch: power iteration with deflation.

Notation follows the final report: A is m x n, G = A^T A is n x n, and
k is the number of singular components we keep. Equation numbers refer to
the report sections "Derivations" (Q1-Q5) and "Algorithm as numbered
mathematics" (steps 1-5). numpy.linalg.svd is never called here; it is
used only in the verification scripts.
"""

import numpy as np

DEFAULT_TOL = 1e-13          # relative residual tolerance, step 2
DEFAULT_MAX_ITER = 20_000    # power-iteration cap per component


# G = A^T A
def my_gram_matrix(A):
    """Gram matrix G = A^T A (step 1; symmetric PSD by Q1).

    Args:
        A: array_like, shape (m, n).

    Returns:
        G: ndarray, shape (n, n).
    """
    A = np.asarray(A, dtype=float)
    return A.T @ A


# v_next = Gv / ||Gv||_2, lambda = v^T Gv
def my_power_iteration(G, start, tol=DEFAULT_TOL, max_iter=DEFAULT_MAX_ITER):
    """Dominant eigenpair of a symmetric matrix by power iteration (step 2).

    Repeats v <- Gv / ||Gv|| and stops when ||Gv - lambda v|| <= tol * ||G||_F.

    Args:
        G: ndarray, shape (n, n), symmetric.
        start: array_like, shape (n,), nonzero starting vector.
        tol: relative residual tolerance.
        max_iter: maximum number of iterations.

    Returns:
        eigenvalue: float, the Rayleigh quotient lambda = v^T G v.
        v: ndarray, shape (n,), unit eigenvector.
        steps: int, number of iterations used.

    Raises:
        ValueError: if the start vector is zero or G maps it to zero.
        RuntimeError: if the iteration does not converge.
    """
    v = np.asarray(start, dtype=float)
    length = np.sqrt(v @ v)
    if length == 0:
        raise ValueError("The starting vector must be nonzero.")
    v = v / length

    scale = np.sqrt(np.sum(G * G))       # ||G||_F
    for step in range(1, max_iter + 1):
        w = G @ v
        length = np.sqrt(w @ w)
        if length == 0:
            raise ValueError("The matrix maps the starting vector to zero.")

        v = w / length
        Gv = G @ v
        eigenvalue = float(v @ Gv)
        residual = Gv - eigenvalue * v

        if np.sqrt(residual @ residual) <= tol * scale:
            return eigenvalue, v, step

    raise RuntimeError(f"Power iteration did not converge in {max_iter} steps.")


# G_next = G - lambda * v * v^T
def my_deflate(G, eigenvalue, v):
    """Rank-one deflation G - lambda v v^T (step 3).

    Args:
        G: ndarray, shape (n, n).
        eigenvalue: float.
        v: ndarray, shape (n,), unit eigenvector of G.

    Returns:
        ndarray, shape (n, n), with the (lambda, v) component removed.
    """
    return G - eigenvalue * np.outer(v, v)


# sigma_i = sqrt(lambda_i)
def my_singular_values(eigenvalues):
    """Singular values sigma_i = sqrt(lambda_i) (step 4, Q1).

    Args:
        eigenvalues: array_like, shape (k,), positive Gram eigenvalues.

    Returns:
        ndarray, shape (k,).
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    if np.any(eigenvalues <= 0):
        raise ValueError("This step requires positive Gram eigenvalues.")
    return np.sqrt(eigenvalues)


# U = (A V) / sigma, dividing each column by its singular value
def my_left_vectors(A, V, sigma):
    """Left singular vectors u_i = A v_i / sigma_i (step 4, Q2).

    Args:
        A: array_like, shape (m, n).
        V: ndarray, shape (n, k), right singular vectors as columns.
        sigma: ndarray, shape (k,), positive singular values.

    Returns:
        U: ndarray, shape (m, k), orthonormal columns.
    """
    return (np.asarray(A, dtype=float) @ V) / sigma


# A_k = U_k diag(sigma_1, ..., sigma_k) V_k^T
def my_reconstruct(U, sigma, V, k):
    """Rank-k reconstruction A_k = sum_{i<=k} sigma_i u_i v_i^T (step 5, Q3).

    Args:
        U: ndarray, shape (m, >=k).
        sigma: ndarray, shape (>=k,).
        V: ndarray, shape (n, >=k).
        k: int, number of components to keep.

    Returns:
        A_k: ndarray, shape (m, n). Its squared error is sum_{i>k} sigma_i^2 (Q5).
    """
    return (U[:, :k] * sigma[:k]) @ V[:, :k].T


# A_k = U_k diag(sigma) V_k^T, where A^T A v_i = sigma_i^2 v_i
def my_svd_power(A, k, seed=0):
    """Leading k singular triplets of A by power iteration with deflation.

    Args:
        A: array_like, shape (m, n), finite real matrix.
        k: int, 1 <= k <= min(m, n), number of components.
        seed: int, seed for the random start vectors.

    Returns:
        sigma: ndarray, shape (k,), descending singular values.
        U: ndarray, shape (m, k), left singular vectors.
        V: ndarray, shape (n, k), right singular vectors.

    Raises:
        ValueError: for invalid input or if k exceeds the numerical rank.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or not np.all(np.isfinite(A)):
        raise ValueError("A must be a finite two-dimensional matrix.")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= min(A.shape):
        raise ValueError("k must be an integer from 1 to min(A.shape).")

    G = my_gram_matrix(A)
    gram_scale = np.sqrt(np.sum(G * G))
    rank_tol = np.finfo(float).eps * max(A.shape) * gram_scale
    rng = np.random.default_rng(seed)

    eigenvalues = []
    right_vectors = []
    for _ in range(k):
        if np.sqrt(np.sum(G * G)) <= rank_tol:
            raise ValueError("k exceeds the numerical rank of A.")

        start = rng.standard_normal(A.shape[1])
        eigenvalue, v, _ = my_power_iteration(G, start)
        if eigenvalue <= rank_tol:
            raise ValueError("k exceeds the numerical rank of A.")

        eigenvalues.append(eigenvalue)
        right_vectors.append(v)
        G = my_deflate(G, eigenvalue, v)

    sigma = my_singular_values(eigenvalues)
    V = np.column_stack(right_vectors)
    U = my_left_vectors(A, V, sigma)
    return sigma, U, V
