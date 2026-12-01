
"""Run the DS5020 SVD compression demo on all four images."""

import argparse
import math

import numpy as np

from demo_analysis import IMAGES, analyze_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run custom SVD compression on four demo images."
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=5,
        help="Reconstruction rank (default: 5).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rank = args.rank

    if not 1 <= rank <= 50:
        raise SystemExit("Error: --rank must be between 1 and 50.")

    print()
    print("=" * 90)
    print("DS5020 - SVD IMAGE COMPRESSION: FOUR-IMAGE DEMONSTRATION")
    print("=" * 90)
    print(f"Algorithm: Custom power iteration with deflation")
    print(f"Demo image resolution: 128 x 128")
    print(f"Selected rank: {rank}")
    print()

    header = (
        f"{'Image':<16}"
        f"{'Energy (%)':>14}"
        f"{'Squared Error':>18}"
        f"{'Storage':>14}"
        f"{'Ratio':>12}"
    )
    print(header)
    print("-" * len(header))

    completed = 0

    for name in IMAGES:
        try:
            result = analyze_image(name, rank=rank)

            numeric_metrics = (
                result["energy_percent"],
                result["squared_error"],
                result["compression_ratio"],
            )

            if not all(math.isfinite(value) for value in numeric_metrics):
                raise ValueError("Non-finite numerical results.")

            if not np.all(np.isfinite(result["reconstructed"])):
                raise ValueError("Reconstruction contains non-finite values.")

            print(
                f"{name:<16}"
                f"{result['energy_percent']:>14.4f}"
                f"{result['squared_error']:>18.6f}"
                f"{result['compressed_storage']:>14,}"
                f"{result['compression_ratio']:>11.2f}x"
            )
            completed += 1

        except (ValueError, RuntimeError, FileNotFoundError) as error:
            print(f"{name:<16} FAILED: {error}")

    print("-" * len(header))
    print(f"Successfully processed: {completed}/{len(IMAGES)} images")

    if completed != len(IMAGES):
        raise SystemExit(1)

    print("PASS: All four image analyses completed successfully.")


if __name__ == "__main__":
    main()
