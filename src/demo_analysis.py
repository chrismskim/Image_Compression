
from pathlib import Path

import numpy as np
from skimage import color, io, transform

from methods import my_svd_power, my_reconstruct


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEMO_SIZE = (128, 128)

IMAGES = {
    "Grace Hopper": "grace_hopper.jpg",
    "Astronaut": "astronaut.png",
    "Cameraman": "cameraman.png",
    "Coffee": "coffee.png",
}


def load_demo_image(name):
    """Load, grayscale, normalize, and resize an image."""
    if name not in IMAGES:
        raise ValueError(f"Unknown image: {name}")

    path = DATA_DIR / IMAGES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = io.imread(path)

    if image.ndim == 3:
        image = color.rgb2gray(image[:, :, :3])
    elif image.ndim == 2:
        image = image.astype(np.float64)

        if np.issubdtype(io.imread(path).dtype, np.integer):
            image /= np.iinfo(io.imread(path).dtype).max
    else:
        raise ValueError("Unsupported image dimensions.")

    image = transform.resize(
        image,
        DEMO_SIZE,
        anti_aliasing=True,
        preserve_range=True,
    )

    return np.clip(image, 0.0, 1.0)


def analyze_image(name, rank=5):
    """Apply our custom SVD and compute compression metrics."""
    image = load_demo_image(name)

    m, n = image.shape

    if not 1 <= rank <= min(m, n):
        raise ValueError("Invalid reconstruction rank.")

    sigma, U, V = my_svd_power(
        image,
        k=rank,
        seed=0,
    )

    reconstructed = my_reconstruct(U, sigma, V, rank)

    original_energy = float(np.sum(image ** 2))
    squared_error = float(np.sum((image - reconstructed) ** 2))

    retained_energy = (
        100.0 * (1.0 - squared_error / original_energy)
    )

    original_storage = m * n
    compressed_storage = rank * (m + n + 1)

    compression_ratio = original_storage / compressed_storage

    return {
        "name": name,
        "rank": rank,
        "original": image,
        "reconstructed": reconstructed,
        "singular_values": sigma,
        "energy_percent": retained_energy,
        "squared_error": squared_error,
        "original_storage": original_storage,
        "compressed_storage": compressed_storage,
        "compression_ratio": compression_ratio,
    }


if __name__ == "__main__":
    print("DS5020 - SVD Image Compression Demo")
    print("=" * 55)

    for name in IMAGES:
        print(f"\nProcessing: {name}")

        result = analyze_image(name, rank=5)

        print(f"Image dimensions: {result['original'].shape}")
        print(f"Rank: {result['rank']}")
        print(f"Energy retained: {result['energy_percent']:.4f}%")
        print(f"Squared error: {result['squared_error']:.6f}")
        print(f"Storage: {result['compressed_storage']} scalars")
        print(f"Compression ratio: {result['compression_ratio']:.2f}x")

    print("\nAll four image analyses completed.")
