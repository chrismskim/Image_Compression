
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from skimage import color, data, transform


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_SIZE = (128, 128)

SAMPLES = {
    "astronaut": data.astronaut,
    "cameraman": data.camera,
    "coffee": data.coffee,
}


def prepare_image(image):
    """Convert a sample image into a normalized grayscale matrix."""
    image = np.asarray(image)

    if image.ndim == 3:
        image = color.rgb2gray(image)
    else:
        image = image.astype(np.float64) / 255.0

    image = transform.resize(
        image,
        OUTPUT_SIZE,
        anti_aliasing=True,
        preserve_range=True,
    )

    return np.clip(image, 0.0, 1.0)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for name, loader in SAMPLES.items():
        image = prepare_image(loader())
        destination = DATA_DIR / f"{name}.png"

        plt.imsave(destination, image, cmap="gray", vmin=0, vmax=1)

        print(
            f"Saved: {destination.name} | "
            f"Shape: {image.shape} | "
            f"Range: [{image.min():.4f}, {image.max():.4f}]"
        )

    print("\nAll three demo images prepared successfully.")


if __name__ == "__main__":
    main()
