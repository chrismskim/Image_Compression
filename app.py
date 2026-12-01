
from pathlib import Path
from io import BytesIO
import sys

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st


# ============================================================
# Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from demo_analysis import IMAGES, analyze_image  # noqa: E402
from baseline import downsample_baseline, quality_scores  # noqa: E402


st.set_page_config(
    page_title="SVD Image Compression Lab",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Custom styling
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1250px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    h1 {
        font-size: 2.1rem !important;
        font-weight: 750 !important;
    }

    h2, h3 {
        margin-top: 0.8rem !important;
    }

    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 12px;
        padding: 14px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.55rem;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Cached custom SVD analysis
# ============================================================

@st.cache_data(show_spinner=False, max_entries=40)
def cached_analysis(name: str, rank: int):
    """
    Run the existing custom SVD implementation.

    Streamlit caches results for repeated image/rank selections.
    """
    return analyze_image(name, rank=rank)


# ============================================================
# Header
# ============================================================

st.title("SVD Image Compression Lab")

st.caption(
    "DS5020 Final Project | Power Iteration + Deflation | "
    "Interactive Image Reconstruction"
)

st.write(
    "Explore how singular value decomposition reduces image "
    "storage while preserving important visual information."
)


# ============================================================
# Sidebar controls
# ============================================================

with st.sidebar:
    st.header("Experiment Controls")

    with st.form("compression_form"):

        selected_image = st.selectbox(
            "Choose an image",
            options=list(IMAGES.keys()),
            index=0,
        )

        rank = st.slider(
            "Reconstruction rank (k)",
            min_value=1,
            max_value=50,
            value=5,
            step=1,
        )

        run_button = st.form_submit_button(
            "Run SVD Compression",
            use_container_width=True,
            type="primary",
        )

    st.divider()

    st.subheader("Algorithm Details")

    st.markdown(
        """
        **SVD method:** Power iteration with deflation

        **Image dimensions:** 128 × 128

        **Image processing:** Grayscale

        **Verification reference:** NumPy SVD

        **Numerical implementation:** NumPy
        """
    )

    st.info(
        "Higher ranks can require more computation because "
        "the custom algorithm calculates singular components "
        "through iterative eigenvalue estimation."
    )

    st.divider()

    st.caption(
        "DS5020 - Introduction to Linear Algebra\n\n"
        "Image Compression and Reconstruction"
    )


# ============================================================
# Perform analysis
# ============================================================

try:
    with st.spinner(
        f"Computing rank-{rank} reconstruction for {selected_image}..."
    ):
        result = cached_analysis(selected_image, rank)

except (ValueError, RuntimeError, FileNotFoundError) as error:
    st.error(f"SVD calculation failed: {error}")
    st.info(
        "Try a smaller rank or choose another image. "
        "Some higher-rank calculations may not converge "
        "within the configured iteration limit."
    )
    st.stop()


original = np.asarray(result["original"], dtype=float)
reconstructed = np.asarray(result["reconstructed"], dtype=float)
display_reconstruction = np.clip(reconstructed, 0.0, 1.0)

energy_percent = result["energy_percent"]
squared_error = result["squared_error"]
compression_ratio = result["compression_ratio"]

original_storage = result["original_storage"]
compressed_storage = result["compressed_storage"]

storage_reduction = (
    100.0 * (1.0 - compressed_storage / original_storage)
)


# ============================================================
# Original vs reconstructed image
# ============================================================

st.subheader(f"Image Reconstruction — {selected_image}")

left_column, right_column = st.columns(
    2,
    gap="medium",
)

with left_column:
    st.markdown("**Original Image**")

    st.image(
        original,
        clamp=True,
        width=350,
    )

with right_column:
    st.markdown(f"**Rank-{rank} Reconstruction**")

    st.image(
        display_reconstruction,
        clamp=True,
        width=350,
    )

st.caption(
    "Both images are displayed at the same dimensions. "
    "Lower ranks generally produce blurrier approximations; "
    "higher ranks retain more details."
)


# ============================================================
# Compression metrics
# ============================================================

st.divider()
st.subheader("Compression Performance")

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric(
        label="Energy Retained",
        value=f"{energy_percent:.2f}%",
    )

with metric2:
    st.metric(
        label="Compression Ratio",
        value=f"{compression_ratio:.2f}x",
    )

with metric3:
    st.metric(
        label="Squared Frobenius Error",
        value=f"{squared_error:.4f}",
    )

with metric4:
    st.metric(
        label="Storage Reduction",
        value=f"{storage_reduction:.2f}%",
    )


# ============================================================
# Baseline: downsampling with the same storage budget
# ============================================================

st.divider()
st.subheader("Baseline: Downsampling at the Same Storage")

baseline_image, baseline_storage, baseline_grid = downsample_baseline(
    original,
    compressed_storage,
)
svd_scores = quality_scores(original, reconstructed)
baseline_scores = quality_scores(original, baseline_image)

svd_column, baseline_column, table_column = st.columns(
    [1, 1, 1.4],
    gap="medium",
)

with svd_column:
    st.markdown(f"**SVD, rank {rank}**")
    st.image(display_reconstruction, clamp=True, width=230)
    st.caption(f"{compressed_storage:,} stored scalars")

with baseline_column:
    st.markdown(
        f"**Downsampled {baseline_grid[0]} × {baseline_grid[1]}**"
    )
    st.image(np.clip(baseline_image, 0.0, 1.0), clamp=True, width=230)
    st.caption(
        f"{baseline_storage:,} stored scalars, upsampled (bilinear)"
    )

with table_column:
    comparison = pd.DataFrame(
        {
            "Our SVD": [
                svd_scores["relative_error"],
                svd_scores["psnr"],
                svd_scores["ssim"],
            ],
            "Downsample": [
                baseline_scores["relative_error"],
                baseline_scores["psnr"],
                baseline_scores["ssim"],
            ],
        },
        index=[
            "Relative error (lower is better)",
            "PSNR in dB (higher is better)",
            "SSIM (higher is better)",
        ],
    )
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)

    svd_wins = svd_scores["ssim"] > baseline_scores["ssim"]
    st.caption(
        ("SVD" if svd_wins else "Downsampling")
        + " has the higher SSIM at this storage budget. "
        "Truncated SVD is the best rank-k approximation (Eckart–Young), "
        "but downsampling is not limited to rank k and uses the "
        "local smoothness of natural images."
    )


# ============================================================
# Energy graph and storage analysis
# ============================================================

st.divider()

graph_column, storage_column = st.columns(
    [1.7, 1],
    gap="large",
)

with graph_column:

    st.subheader("Cumulative Energy Retention")

    singular_values = np.asarray(
        result["singular_values"],
        dtype=float,
    )

    total_energy = float(np.sum(original ** 2))

    component_energy = (
        100.0
        * np.cumsum(singular_values ** 2)
        / total_energy
    )

    energy_dataframe = pd.DataFrame(
        {
            "Rank": np.arange(
                1,
                len(singular_values) + 1,
            ),
            "Energy Retained (%)": component_energy,
        }
    ).set_index("Rank")

    st.line_chart(
        energy_dataframe,
        height=290,
    )

    st.caption(
        "Shows cumulative energy from the extracted singular "
        "components, up to the selected rank."
    )


with storage_column:

    st.subheader("Storage Analysis")

    st.metric(
        "Original Storage",
        f"{original_storage:,} scalars",
    )

    st.metric(
        "Compressed Storage",
        f"{compressed_storage:,} scalars",
    )

    st.write(
        f"**Selected rank:** {rank}"
    )

    st.write(
        f"**Image dimensions:** "
        f"{original.shape[0]} × {original.shape[1]}"
    )

    st.caption(
        "The compression ratio is based on theoretical "
        "scalar counts, not actual PNG/JPEG file sizes."
    )


# ============================================================
# Error visualization
# ============================================================

st.divider()
st.subheader("Reconstruction Error")

error_column, explanation_column = st.columns(
    [1, 1.5],
    gap="large",
)

with error_column:

    absolute_error = np.abs(
        original - reconstructed
    )

    max_error = float(np.max(absolute_error))

    if max_error > 0:
        normalized_error = absolute_error / max_error
    else:
        normalized_error = np.zeros_like(absolute_error)

    st.image(
        normalized_error,
        clamp=True,
        width=300,
        caption="Absolute error map (normalized for visibility)",
    )


with explanation_column:

    st.markdown(
        """
        The error map highlights differences between the
        original image and the reconstructed approximation.

        **Darker regions** represent smaller reconstruction
        differences.

        **Brighter regions** represent larger reconstruction
        differences.

        Increasing the reconstruction rank generally reduces
        the error for a correctly computed truncated SVD.
        """
    )

    st.metric(
        "Squared Reconstruction Error",
        f"{squared_error:.6f}",
    )


# ============================================================
# Download reconstructed image
# ============================================================

st.divider()
st.subheader("Export Reconstruction")

output_array = (
    display_reconstruction * 255.0
).round().astype(np.uint8)

output_image = Image.fromarray(output_array)

buffer = BytesIO()

output_image.save(
    buffer,
    format="PNG",
)

file_name = (
    f"{selected_image.lower().replace(' ', '_')}"
    f"_rank_{rank}.png"
)

st.download_button(
    label="Download Reconstructed Image",
    data=buffer.getvalue(),
    file_name=file_name,
    mime="image/png",
    type="primary",
)


# ============================================================
# Footer
# ============================================================

st.divider()

st.caption(
    "DS5020 Final Project — Image Compression and "
    "Reconstruction Using Singular Value Decomposition"
)
