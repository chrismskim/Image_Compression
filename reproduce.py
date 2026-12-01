"""Regenerate every number and figure in the project, then run the tests.

Usage (from the repository root, with the virtual environment active):

    python reproduce.py

Each step runs as its own process, in the order of the report. The script
stops at the first failure and prints a summary at the end.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Iteration 2: reference SVD on the photo", ["src/load_image.py"]),
    ("Iteration 2: rank-5 simulation", ["src/simulate.py"]),
    ("Worked 2 x 2 example", ["src/small_example.py"]),
    ("Simulation checks vs. NumPy", ["src/check_simulation.py"]),
    ("Grace Hopper photo, ranks 5-50", ["src/run_real.py"]),
    ("Gaussian-noise uncertainty analysis", ["src/uncertainty_analysis.py"]),
    ("Baseline: SVD vs. downsampling", ["src/baseline_comparison.py"]),
    ("Four-image demo, rank 5", ["src/run_all_images.py", "--rank", "5"]),
    ("Four-image demo, rank 10", ["src/run_all_images.py", "--rank", "10"]),
    ("Demo verification vs. NumPy", ["src/verify_demo.py"]),
    ("Unit tests", ["-m", "unittest", "discover", "-s", "tests"]),
]


def main():
    env = dict(os.environ, MPLBACKEND="Agg")   # save figures without opening windows
    results = []
    for title, args in STEPS:
        print(f"\n=== {title} ===", flush=True)
        start = time.time()
        code = subprocess.call([sys.executable, *args], cwd=ROOT, env=env)
        results.append((title, code, time.time() - start))
        if code != 0:
            break

    print("\n=== Summary ===")
    for title, code, seconds in results:
        print(f"{'PASS' if code == 0 else 'FAIL'}  {seconds:6.1f}s  {title}")
    failed = [r for r in results if r[1] != 0]
    if failed or len(results) < len(STEPS):
        sys.exit(1)
    print("\nAll steps passed. Figures are in figures/, tables in docs/.")


if __name__ == "__main__":
    main()
