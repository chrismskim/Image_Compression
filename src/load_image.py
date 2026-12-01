"""Iteration 2 real-image analysis with the reference SVD in svd_core.py.

Source image: Matplotlib's Grace Hopper sample photo (data/grace_hopper.jpg).
Pixels stay on the 0-255 scale here; the final pipeline (run_real.py) uses
our power-iteration SVD and rescales to [0, 1].

Outputs:
    figures/real_reconstructions.png, figures/real_energy.png,
    docs/real_image_results.csv, docs/real_generated.tex
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from svd_core import metrics, reconstruct, svd_from_scratch

BASE = Path(__file__).resolve().parents[1]
LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])  # ITU-R BT.601
RANKS = [5, 10, 20, 40]
ENERGY_TARGET = 0.95
FIGURE_DPI = 170


def load_grayscale(path):
    """Return the image as an m x n float matrix of luminance values (0-255)."""
    original = plt.imread(path)
    if original.ndim == 3:
        return original[:, :, :3].astype(float) @ LUMINANCE_WEIGHTS
    return original.astype(float)


def plot_reconstructions(A, U, s, Vt, ranks, path):
    """Save the original image next to its rank-k reconstructions."""
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(15, 3.5))
    axes[0].imshow(A, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original grayscale")
    for ax, k in zip(axes[1:], ranks):
        ax.imshow(np.clip(reconstruct(U, s, Vt, k), 0, 255), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Rank {k}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_energy(s, k95, path):
    """Save the retained-energy curve ER(k) with the 95% threshold."""
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(s) + 1), 100 * energy)
    ax.axhline(100 * ENERGY_TARGET, color="gray", linestyle="--")
    ax.axvline(k95, color="gray", linestyle="--")
    ax.set(
        xlabel="Retained rank k",
        ylabel="Energy retained (%)",
        title=f"Grayscale Photo: 95% Energy at k={k95}",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def write_latex(path, A, s, k95, rows):
    """Write the numbers used in the Iteration 2 report as LaTeX macros."""
    m, n = A.shape
    macros = [
        ("ImageRows", m),
        ("ImageCols", n),
        ("ImageRank", len(s)),
        ("ImageKAtNinetyFive", k95),
        ("ImageMin", f"{A.min():.2f}"),
        ("ImageMax", f"{A.max():.2f}"),
    ]
    with open(path, "w") as f:
        for name, value in macros:
            f.write("\\newcommand{\\" + name + "}{" + str(value) + "}\n")
        f.write(r"\newcommand{\RealTable}{" + "\n")
        f.write(r"\begin{tabular}{rrrrr}\toprule $k$ & Squared error & Storage"
                r" & Ratio & Energy (\%)\\\midrule" + "\n")
        for d in rows:
            f.write(f"{d['rank']} & {d['sq_error']:.2f} & {d['stored_scalars']}"
                    f" & {d['compression_ratio']:.2f} & {d['energy_percent']:.2f} \\\\ \n")
        f.write(r"\bottomrule\end{tabular}" + "\n}\n")


def main():
    A = load_grayscale(BASE / "data" / "grace_hopper.jpg")
    assert not np.isnan(A).any()

    U, s, Vt = svd_from_scratch(A)
    rows = [metrics(A, reconstruct(U, s, Vt, k), s, k) for k in RANKS]

    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    k95 = int(np.searchsorted(energy, ENERGY_TARGET) + 1)

    plot_reconstructions(A, U, s, Vt, RANKS, BASE / "figures" / "real_reconstructions.png")
    plot_energy(s, k95, BASE / "figures" / "real_energy.png")
    df = pd.DataFrame(rows)
    df.to_csv(BASE / "docs" / "real_image_results.csv", index=False)
    write_latex(BASE / "docs" / "real_generated.tex", A, s, k95, rows)

    print("Image size", A.shape, "pixel range", A.min(), A.max(),
          "nonfinite pixels", np.size(A) - np.isfinite(A).sum())
    print("k95", k95, "all ranks", len(s))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
