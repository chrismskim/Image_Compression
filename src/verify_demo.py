
"""Verify the four-image custom SVD demo against NumPy SVD."""

import numpy as np

from demo_analysis import IMAGES, analyze_image, load_demo_image


TEST_RANKS = (5, 10)
RELATIVE_TOLERANCE = 1e-5


def main():
    print("=" * 85)
    print("DS5020 - FOUR-IMAGE SVD NUMERICAL VERIFICATION")
    print("=" * 85)

    failures = []

    for name in IMAGES:
        image = load_demo_image(name)

        # NumPy computes the reference full SVD.
        U_ref, sigma_ref, Vt_ref = np.linalg.svd(
            image,
            full_matrices=False,
        )

        image_norm = np.linalg.norm(image, ord="fro")

        for rank in TEST_RANKS:
            custom = analyze_image(name, rank=rank)

            reference = (
                U_ref[:, :rank] * sigma_ref[:rank]
            ) @ Vt_ref[:rank, :]

            custom_reconstruction = custom["reconstructed"]

            # Compare reconstructed matrices, not singular-vector
            # signs, because singular-vector directions are
            # mathematically sign-ambiguous.
            relative_difference = (
                np.linalg.norm(
                    custom_reconstruction - reference,
                    ord="fro",
                ) / image_norm
            )

            reference_error = float(
                np.sum(sigma_ref[rank:] ** 2)
            )

            custom_error = custom["squared_error"]

            relative_error_difference = (
                abs(custom_error - reference_error)
                / max(1.0, reference_error)
            )

            passed = (
                np.isfinite(relative_difference)
                and np.isfinite(relative_error_difference)
                and relative_difference <= RELATIVE_TOLERANCE
                and relative_error_difference <= RELATIVE_TOLERANCE
            )

            status = "PASS" if passed else "FAIL"

            print(
                f"{name:<14} "
                f"k={rank:<2} "
                f"Reconstruction diff={relative_difference:.3e} "
                f"Error diff={relative_error_difference:.3e} "
                f"{status}"
            )

            if not passed:
                failures.append((name, rank))

    print("-" * 85)

    if failures:
        print(f"FAIL: {len(failures)} verification cases failed.")
        raise SystemExit(1)

    print(
        f"PASS: All {len(IMAGES) * len(TEST_RANKS)} "
        "numerical verification cases passed."
    )


if __name__ == "__main__":
    main()
