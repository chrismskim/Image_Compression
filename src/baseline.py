"""Downsampling baseline and image-quality scores.

The baseline stores the image on a smaller grid that uses (about) the same
number of scalars as the rank-k SVD factors, k(m + n + 1), and upsamples it
back to the original size with bilinear interpolation.
"""

import numpy as np
from skimage import transform
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def downsample_grid(m, n, budget):
    """Largest grid with the image's aspect ratio that fits the scalar budget."""
    if budget < 1:
        raise ValueError("The storage budget must be at least one scalar.")
    rows = min(m, max(1, int(np.floor(np.sqrt(budget * m / n)))))
    cols = min(n, max(1, int(np.floor(budget / rows))))
    return rows, cols


def downsample_baseline(A, budget):
    """Return the restored image, the scalars it stores, and the grid size."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    rows, cols = downsample_grid(m, n, budget)
    small = transform.resize(A, (rows, cols), anti_aliasing=True, preserve_range=True)
    restored = transform.resize(small, (m, n), order=1, preserve_range=True)
    return restored, rows * cols, (rows, cols)


def quality_scores(A, A_hat):
    """Relative Frobenius error, PSNR (dB) and SSIM for images in [0, 1]."""
    A = np.asarray(A, dtype=float)
    A_hat = np.clip(np.asarray(A_hat, dtype=float), 0.0, 1.0)
    rel_error = float(np.linalg.norm(A - A_hat) / np.linalg.norm(A))
    psnr = float(peak_signal_noise_ratio(A, A_hat, data_range=1.0))
    ssim = float(structural_similarity(A, A_hat, data_range=1.0))
    return {"relative_error": rel_error, "psnr": psnr, "ssim": ssim}
