
"""Probability and uncertainty analysis for the SVD simulation."""

import numpy as np

from simulate import simulate_low_rank


def main():
    m, n = 120, 80
    noise_std = 0.01
    seed = 0

    # Generate the existing Iteration 2/3 simulation.
    A, A_true = simulate_low_rank(
        m=m, n=n, r=5, noise=noise_std, seed=seed
    )

    # Recover the actual added noise.
    epsilon = A - A_true

    # Theoretical Gaussian-noise quantities.
    theoretical_mean = 0.0
    theoretical_variance = noise_std**2
    theoretical_squared_noise = m * n * theoretical_variance

    # Empirical measurements.
    empirical_mean = np.mean(epsilon)
    empirical_variance = np.var(epsilon)
    empirical_std = np.std(epsilon)
    empirical_squared_noise = np.sum(epsilon**2)

    print("DS5020 Final Project - Probability and Uncertainty")
    print("=" * 55)

    print(f"Matrix dimensions: {m} x {n}")
    print(f"Noise standard deviation: {noise_std}")
    print(f"Random seed: {seed}")

    print("\nTheoretical vs. Empirical Noise Statistics")
    print("-" * 55)

    print(
        f"Mean:              {theoretical_mean:.8f}"
        f"   vs. {empirical_mean:.8f}"
    )
    print(
        f"Variance:          {theoretical_variance:.8f}"
        f"   vs. {empirical_variance:.8f}"
    )
    print(
        f"Standard deviation:{noise_std:.8f}"
        f"   vs. {empirical_std:.8f}"
    )
    print(
        f"Total squared noise:{theoretical_squared_noise:.8f}"
        f"   vs. {empirical_squared_noise:.8f}"
    )

    # Verify the noise has the expected statistical scale.
    assert abs(empirical_mean) < 5 * noise_std / np.sqrt(m * n)
    assert abs(empirical_variance - theoretical_variance) < 0.1 * theoretical_variance

    print("\nPASS: Empirical noise statistics are consistent")
    print("with the theoretical Gaussian-noise model.")


if __name__ == "__main__":
    main()
