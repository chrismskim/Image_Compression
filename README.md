
# DS5020 Final Project - Image Compression Using SVD

**Project:** Image Compression and Reconstruction Using Singular Value Decomposition  
**Course:** DS5020 - Introduction to Linear Algebra  
**Semester:** Fall 2026

## Team Members

- Minseong Kim - Iteration 2 Project Leader
- Vaenkatakrishnan Srinivasan - Iteration 3 Project Leader

## Project Overview

This project investigates image compression using truncated Singular Value Decomposition (SVD).

We convert a real photograph into a grayscale matrix and reconstruct it using different ranks. We analyze how the retained rank affects image quality, Frobenius reconstruction error, energy retention, and theoretical storage cost.

The project emphasizes mathematical derivations, a from-scratch NumPy implementation, reproducible simulations, and numerical verification.

### Project Development

- Iteration 1: Project proposal, mathematical plan, and responsibilities.
- Iteration 2: Mathematical derivations, image analysis, and rank-five simulation.
- Iteration 3: From-scratch SVD using power iteration with deflation, worked example, and verification.
- Final Project: Probability and uncertainty analysis, consolidated mathematical report, and final verification.

## Mathematical Foundation

For a grayscale image matrix A of size m x n, Singular Value Decomposition gives:

A = U Sigma V^T

The rank-k approximation is:

A_k = sum(i=1 to k) sigma_i u_i v_i^T

The squared Frobenius reconstruction error satisfies:

||A - A_k||_F^2 = sum(i=k+1 to r) sigma_i^2

The theoretical storage requirement is:

Storage(k) = k(m + n + 1)

The original image requires m*n scalar values.

The retained energy percentage is:

Energy(k) = 100 * sum(i=1 to k) sigma_i^2 / ||A||_F^2

Our objective is to find the smallest rank retaining at least 95% of the image energy.

## Implementation

The final SVD algorithm is implemented in `src/methods.py`.

It uses:

1. Gram matrix computation: G = A^T A
2. Power iteration to estimate dominant eigenpairs
3. Rank-one deflation to recover subsequent components
4. Singular values from square roots of Gram eigenvalues
5. Left singular vectors from u_i = A v_i / sigma_i
6. Rank-k image reconstruction

The core algorithm uses NumPy matrix operations rather than NumPy's built-in SVD solver.

`numpy.linalg.svd()` is used only as a reference for verification in the Iteration 3 implementation.

## Installation

Run these commands from the repository root using Windows PowerShell.

Create the virtual environment:

```powershell
python -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the virtual environment and dependencies are already installed, skip these installation steps.

## Running the Project

### 1. Unit Tests

```powershell
python -m unittest discover -s tests -v
```

Expected result: 2 existing unit tests pass.

### 2. Small Worked Example

```powershell
python src\small_example.py
```

Computes the SVD of the assigned 2 x 2 matrix and verifies the rank-one approximation.

### 3. Simulation Verification

```powershell
python src\check_simulation.py
```

Runs the rank-five simulation, checks the implementation against NumPy SVD, performs the rank-eight stress test, and measures subspace recovery across three sample sizes.

### 4. Real-Image Analysis

```powershell
python src\run_real.py
```

Performs SVD image reconstruction, calculates retained energy and storage requirements, and verifies the numerical results against NumPy SVD.

### 5. Probability and Uncertainty Analysis

```powershell
python src\uncertainty_analysis.py
```

Computes theoretical and experimental Gaussian-noise statistics using the reproducible rank-five simulation.

## Results

### Small Worked Example

The assigned matrix is:

A = [[3, 0], [4, 5]]

The Gram matrix is:

G = [[25, 20], [20, 25]]

Its eigenvalues are 45 and 5.

The corresponding singular values are:

- sigma_1 = 3 * sqrt(5)
- sigma_2 = sqrt(5)

The rank-one reconstruction is:

A_1 = [[1.5, 1.5], [4.5, 4.5]]

The squared Frobenius reconstruction error is exactly 5, equal to the square of the discarded singular value.

### Rank-Five Simulation

Simulation parameters:

- Matrix dimensions: 120 x 80
- Clean signal rank: 5
- Gaussian noise standard deviation: 0.01
- Random seed: 0

The rank-five squared reconstruction error is:

0.873022217597

This matches the discarded singular-value energy to numerical precision.

| Verification | Maximum absolute difference |
|---|---:|
| Top-five singular values vs. NumPy | 8.527e-14 |
| Left singular vectors, signs aligned | 5.110e-13 |
| Right singular vectors, signs aligned | 4.780e-13 |
| Rank-five squared error vs. discarded energy | 1.110e-15 |
| Rank-eight squared error vs. discarded energy | 2.220e-15 |

The rank-eight stress test also converged for the tested simulation.

### Sample-Size Experiment

The simulation measured right-singular-subspace recovery across eight random seeds.

| Number of rows | Median subspace error |
|---:|---:|
| 120 | 2.993625e-03 |
| 480 | 1.458238e-03 |
| 1920 | 7.371062e-04 |

The observed error approximately halves whenever the number of rows quadruples.

### Real-Image Results

The real image is a Grace Hopper photograph supplied as `data/grace_hopper.jpg`.

It is converted from RGB to grayscale and scaled to [0, 1].

Image dimensions: 600 x 512

Original storage: 307,200 scalar values.

| Rank | Energy retained | Stored scalars | Squared Frobenius error |
|---:|---:|---:|---:|
| 5 | 87.9961% | 5,565 | 6056.161296 |
| 15 | 95.1240% | 16,695 | 2460.013806 |
| 20 | 96.3187% | 22,260 | 1857.297564 |
| 50 | 98.8120% | 55,650 | 599.387224 |

The smallest rank retaining at least 95% of the image energy is **15**.

Rank 14 retains 94.7804%, while rank 15 retains 95.1240%.

At rank 15, the theoretical original-to-factor storage ratio is approximately **18.40x**.

The top 50 singular values agree with NumPy SVD to a maximum absolute difference of 7.105e-14.

These storage measurements count numerical scalar values, not actual encoded image-file sizes.

## Probability and Uncertainty Analysis

The simulation follows the model:

A = A_true + epsilon

where each noise entry is independently distributed as:

epsilon_ij ~ Normal(0, 0.01^2)

The theoretical noise mean is 0 and its variance is 0.0001.

For a 120 x 80 matrix, the expected total squared noise is:

E[||epsilon||_F^2] = 120 * 80 * 0.0001 = 0.96

The measured results for seed 0 were:

| Quantity | Theoretical | Experimental |
|---|---:|---:|
| Mean | 0 | 0.00011311 |
| Variance | 0.00010000 | 0.00010053 |
| Standard deviation | 0.01000000 | 0.01002667 |
| Total squared noise | 0.96000000 | 0.96525019 |

The observed variance differs from the theoretical variance by approximately 0.53%.

The statistical results are consistent with the specified Gaussian-noise model.

The noise magnitude is different from the rank-five SVD reconstruction error and should not be interpreted as the same quantity.

## Visualizations

The repository includes the following Iteration 3 figures:

- [Real-image reconstructions](figures/iteration3_real_reconstructions.png)
- [Retained-energy graph](figures/iteration3_real_energy.png)
- [Simulation sample-size analysis](figures/iteration3_simulation_sample_size.png)

The existing Iteration 2 figures and results remain available in their original locations.

## Project Structure

```text
Image_Compression/
|
|-- data/
|   |-- grace_hopper.jpg
|
|-- src/
|   |-- methods.py
|   |-- svd_core.py
|   |-- simulate.py
|   |-- small_example.py
|   |-- check_simulation.py
|   |-- run_real.py
|   |-- uncertainty_analysis.py
|   |-- load_image.py
|
|-- tests/
|   |-- test_svd.py
|
|-- figures/
|   |-- iteration3_real_reconstructions.png
|   |-- iteration3_real_energy.png
|   |-- iteration3_simulation_sample_size.png
|   |-- additional Iteration 2 figures
|
|-- docs/
|   |-- DS5020_Iteration2_Report.pdf
|   |-- DS5020_Iteration3_Report.pdf
|   |-- DS5020_Final_Project_Report.pdf
|   |-- DS5020_Project_Plan.xlsx
|
|-- requirements.txt
|-- README.md
```

The final report PDF will be added to `docs/` as part of final-project preparation.

## Reports and Project Plan

- [Iteration 2 Report](docs/DS5020_Iteration2_Report.pdf)
- [Iteration 3 Report](docs/DS5020_Iteration3_Report.pdf)
- [Final Project Report](docs/DS5020_Final_Project_Report.pdf)
- [Project Plan](docs/DS5020_Project_Plan.xlsx)

The final report includes the mathematical appendix,
image-compression experiments, numerical verification,
probability and uncertainty analysis, and conclusions.


## Interactive Dashboard and Four-Image Demonstration

The project includes an interactive Streamlit dashboard and a terminal-based demonstration for four grayscale images.

### Demonstration Images

| Image | Source file |
|---|---|
| Grace Hopper | `data/grace_hopper.jpg` |
| Astronaut | `data/astronaut.png` |
| Cameraman | `data/cameraman.png` |
| Coffee | `data/coffee.png` |

All four images are resized to 128 x 128 pixels for the demonstration.

The original full-resolution Grace Hopper experiment remains unchanged.

### Launch the Streamlit Dashboard

From the repository root:

```powershell
python -m streamlit run app.py
```

The dashboard provides:

- Selection between four images
- Adjustable reconstruction rank
- Original and reconstructed images
- Retained energy and squared reconstruction error
- Theoretical compression ratio and storage reduction
- Cumulative singular-component energy plot
- Reconstruction error visualization
- PNG export of the reconstructed image

The dashboard uses the custom power-iteration and deflation implementation in `src/methods.py`.

### Terminal Demonstration

Run all four images at rank 5:

```powershell
python src\run_all_images.py
```

Run all four images at rank 10:

```powershell
python src\run_all_images.py --rank 10
```

### Four-Image Results

| Image | Energy at rank 5 | Energy at rank 10 |
|---|---:|---:|
| Grace Hopper | 91.0824% | 95.8502% |
| Astronaut | 93.1960% | 97.0923% |
| Cameraman | 98.0526% | 99.0748% |
| Coffee | 96.3280% | 98.4147% |

The theoretical original-to-factor storage ratios are:

- Rank 5: approximately 12.75x
- Rank 10: approximately 6.38x

These measurements are based on scalar counts rather than encoded image file sizes.

### Numerical Verification

Run:

```powershell
python src\verify_demo.py
```

The verification compares our custom rank-5 and rank-10 reconstructions with NumPy's reference SVD for each image.

All eight numerical comparisons passed with a relative tolerance of 1e-5.

The largest relative reconstruction difference observed was approximately 8.259e-13.

The existing two repository unit tests also passed:

```powershell
python -m unittest discover -s tests -v
```

Higher reconstruction ranks are available in the dashboard but have not been independently verified across all four images.

### Demo Implementation Files

- `app.py` - Interactive Streamlit dashboard
- `src/demo_analysis.py` - Shared image loading and SVD analysis
- `src/prepare_demo_images.py` - Sample-image preparation
- `src/run_all_images.py` - Terminal demonstration
- `src/verify_demo.py` - Numerical verification against NumPy

The three additional images originate from the scikit-image example-data collection. Review the applicable image attribution and redistribution terms before publicly distributing the dataset.


## Limitations

- Forming the Gram matrix squares the condition number for nonzero singular values, potentially reducing numerical accuracy.
- Power iteration can converge slowly when adjacent eigenvalues are close.
- Theoretical scalar-count compression is not the same as actual compressed-file size.
- Retained Frobenius energy is a mathematical quality measure and does not fully represent human visual perception.
- The implementation has been verified on the documented worked example, simulation, and real photograph; this does not guarantee identical numerical accuracy for every possible matrix.

## Conclusion

The project demonstrates that low-rank SVD can reduce the numerical storage required to represent a grayscale image while preserving much of its matrix energy.

For the tested photograph, rank 15 retains 95.1240% of its energy while requiring approximately 18.40 times fewer scalar values than the original dense image.

The custom power-iteration and deflation implementation agrees closely with NumPy SVD on the tested matrices.

The project combines mathematical derivations, numerical implementation, simulation verification, uncertainty analysis, and real-image experiments.
