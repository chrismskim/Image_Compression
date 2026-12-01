"""Compare rank-k SVD with a downsampling baseline at the same storage budget.

Baseline: block-average the image onto a smaller grid with (about) the same
number of stored scalars as the rank-k factors, then upsample it back to the
original size with bilinear interpolation (see src/baseline.py).

Metrics: relative Frobenius error, PSNR (dB) and SSIM.

Outputs:
    docs/baseline_results.csv
    figures/baseline_comparison.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline import downsample_baseline, quality_scores
from methods import my_reconstruct, my_svd_power
from run_real import load_grayscale

RANKS = (5, 15, 50)
FIGURE_DPI = 170


def row(label, stored, total, s):
    return (f"{label:<28}{stored:>9,}{total / stored:>9.1f}x"
            f"{s['relative_error']:>12.4f}{s['psnr']:>8.2f}{s['ssim']:>8.3f}")


def plot_comparison(df, path):
    """Grouped bars of PSNR and SSIM for SVD vs. downsampling at each budget."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(RANKS))
    width = 0.38
    for ax, metric, label in [(axes[0], "psnr", "PSNR (dB)"), (axes[1], "ssim", "SSIM")]:
        svd = df[df.method == "SVD"][metric].to_numpy()
        down = df[df.method == "Downsample"][metric].to_numpy()
        ax.bar(x - width / 2, svd, width, label="Our SVD")
        ax.bar(x + width / 2, down, width, label="Downsample")
        ax.set_xticks(x, [f"k = {k}" for k in RANKS])
        ax.set(xlabel="Storage budget (same as rank k)", ylabel=label,
               title=f"{label}, higher is better")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    A = load_grayscale(root / "data" / "grace_hopper.jpg")
    m, n = A.shape
    sigma, U, V = my_svd_power(A, k=max(RANKS))

    print(f"Image: {m} x {n} ({m * n:,} scalars)")
    print(f"{'Method':<28}{'Stored':>9}{'Ratio':>10}{'Rel. error':>12}{'PSNR':>8}{'SSIM':>8}")
    print("-" * 75)
    print(row("Mean pixel value", 1, m * n, quality_scores(A, np.full_like(A, A.mean()))))

    records = []
    for k in RANKS:
        budget = k * (m + n + 1)
        svd_scores = quality_scores(A, my_reconstruct(U, sigma, V, k))
        print(row(f"SVD rank {k}", budget, m * n, svd_scores))
        records.append({"rank": k, "method": "SVD", "stored_scalars": budget, **svd_scores})

        A_ds, stored, grid = downsample_baseline(A, budget)
        ds_scores = quality_scores(A, A_ds)
        print(row(f"Downsample {grid[0]}x{grid[1]}", stored, m * n, ds_scores))
        records.append({"rank": k, "method": "Downsample", "stored_scalars": stored,
                        "grid": f"{grid[0]}x{grid[1]}", **ds_scores})

    df = pd.DataFrame(records)
    df.to_csv(root / "docs" / "baseline_results.csv", index=False)
    plot_comparison(df, root / "figures" / "baseline_comparison.png")
    print("\nSaved docs/baseline_results.csv and figures/baseline_comparison.png")


if __name__ == "__main__":
    main()
