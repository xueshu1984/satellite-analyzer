"""
Example 2: Spectral Analysis Deep Dive

This example focuses on spectral indices and their applications:
- NDVI for vegetation health
- NDWI for water detection
- NDBI for urban area detection
- EVI for enhanced vegetation monitoring
- Custom spectral analysis workflows
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from satellite_analyzer.data_loader import DataLoader
from satellite_analyzer.preprocessing import Preprocessor
from satellite_analyzer.analysis import Analyzer
from satellite_analyzer.visualization import Visualizer

import numpy as np
import matplotlib.pyplot as plt


def compare_indices():
    """Compare multiple spectral indices side by side."""
    print("=" * 60)
    print("Spectral Index Comparison")
    print("=" * 60)

    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir="./output")
    processor = Preprocessor()

    # Generate synthetic data
    print("\nGenerating synthetic satellite data...")
    data = loader.create_synthetic_data(
        width=512, height=512, bands=5, satellite_type="sentinel2"
    )
    arr = data["array"]

    # Preprocess
    normalized = processor.normalize(arr, method="percentile")

    # Band mapping for 5 bands (Blue, Green, Red, NIR, SWIR)
    band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3, "swir": 4}

    # Compute all available indices
    indices = ["ndvi", "ndwi", "ndbi", "evi", "savi", "ndmi", "gndvi"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    # First panel: RGB
    rgb = normalized[[2, 1, 0], :, :].transpose(1, 2, 0)
    for i in range(3):
        p_low, p_high = np.percentile(rgb[:, :, i], 2), np.percentile(rgb[:, :, i], 98)
        rgb[:, :, i] = np.clip((rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1)
    axes[0].imshow(np.clip(rgb, 0, 1))
    axes[0].set_title("RGB Composite")
    axes[0].axis("off")

    # Compute and display indices
    for i, idx in enumerate(indices):
        try:
            result = analyzer.compute_spectral_index(normalized, idx, band_mapping)

            # Choose appropriate colormap
            cmap = "RdYlGn" if idx in ["ndvi", "evi", "savi", "gndvi"] else "Blues"
            if idx == "ndbi":
                cmap = "Reds"

            im = axes[i + 1].imshow(result, cmap=cmap, vmin=-1, vmax=1)
            axes[i + 1].set_title(f"{idx.upper()}\n(mean: {result.mean():.3f})")
            axes[i + 1].axis("off")
            plt.colorbar(im, ax=axes[i + 1], shrink=0.8)

            print(
                f"  {idx.upper()}: mean={result.mean():.4f}, "
                f"min={result.min():.4f}, max={result.max():.4f}"
            )
        except Exception as e:
            axes[i + 1].text(
                0.5,
                0.5,
                f"Error: {str(e)}",
                ha="center",
                va="center",
                transform=axes[i + 1].transAxes,
            )
            axes[i + 1].axis("off")

    # Last panel: histogram
    for idx in indices:
        try:
            result = analyzer.compute_spectral_index(normalized, idx, band_mapping)
            axes[7].hist(result.flatten(), bins=100, alpha=0.5, label=idx.upper())
        except:
            pass
    axes[7].set_xlabel("Index Value")
    axes[7].set_ylabel("Frequency")
    axes[7].set_title("Index Distribution")
    axes[7].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig("./output/spectral_comparison.png", dpi=150, bbox_inches="tight")
    print(f"\nComparison saved to output/spectral_comparison.png")


def vegetation_analysis():
    """Detailed vegetation health analysis."""
    print("\n" + "=" * 60)
    print("Vegetation Health Analysis")
    print("=" * 60)

    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir="./output")
    processor = Preprocessor()

    # Generate data with vegetation features
    data = loader.create_synthetic_data(width=512, height=512, bands=4)
    arr = data["array"]
    normalized = processor.normalize(arr, method="percentile")

    band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3}

    # Comprehensive vegetation analysis
    veg_result = analyzer.detect_vegetation(
        normalized,
        band_mapping=band_mapping,
        thresholds={
            "water": -0.1,
            "bare_soil": 0.1,
            "sparse_veg": 0.2,
            "dense_veg": 0.5,
        },
    )

    # Display results
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # NDVI map
    im0 = axes[0, 0].imshow(veg_result["ndvi"], cmap="RdYlGn", vmin=-1, vmax=1)
    axes[0, 0].set_title("NDVI Map")
    axes[0, 0].axis("off")
    plt.colorbar(im0, ax=axes[0, 0], shrink=0.8)

    # Classification
    cmap = plt.cm.RdYlGn
    im1 = axes[0, 1].imshow(veg_result["classification"], cmap=cmap, vmin=0, vmax=4)
    axes[0, 1].set_title("Vegetation Classification")
    axes[0, 1].axis("off")

    # Add legend
    legend_labels = ["Water/Non-veg", "Bare Soil", "Sparse", "Moderate", "Dense"]
    for i, label in enumerate(legend_labels):
        axes[0, 1].plot([], [], color=cmap(i / 4), label=label, linewidth=4)
    axes[0, 1].legend(loc="upper right")

    # Histogram
    axes[1, 0].hist(veg_result["ndvi"].flatten(), bins=100, color="green", alpha=0.7)
    axes[1, 0].set_xlabel("NDVI Value")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("NDVI Distribution")
    axes[1, 0].axvline(
        x=0.2, color="orange", linestyle="--", label="Vegetation threshold"
    )
    axes[1, 0].axvline(x=0.5, color="red", linestyle="--", label="Dense vegetation")
    axes[1, 0].legend()

    # Statistics bar chart
    stats = veg_result["statistics"]
    classes = list(stats.keys())
    percentages = [stats[c]["percentage"] for c in classes]
    colors = [cmap(i / 4) for i in range(5)]

    axes[1, 1].barh(classes, percentages, color=colors)
    axes[1, 1].set_xlabel("Percentage (%)")
    axes[1, 1].set_title("Vegetation Distribution")

    # Add value labels
    for i, pct in enumerate(percentages):
        axes[1, 1].text(pct + 0.5, i, f"{pct:.1f}%", va="center")

    plt.tight_layout()
    fig.savefig("./output/vegetation_analysis.png", dpi=150, bbox_inches="tight")

    print("\nVegetation Statistics:")
    for class_name, stats in veg_result["statistics"].items():
        print(f"  {class_name}:")
        print(f"    Coverage: {stats['percentage']:.1f}%")
        print(f"    Pixels: {stats['count']:,}")
        print(f"    Mean NDVI: {stats['mean_ndvi']:.3f}")

    print(f"\nAnalysis saved to output/vegetation_analysis.png")


def water_analysis():
    """Water body detection and analysis."""
    print("\n" + "=" * 60)
    print("Water Body Detection Analysis")
    print("=" * 60)

    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir="./output")
    processor = Preprocessor()

    data = loader.create_synthetic_data(width=512, height=512, bands=4)
    arr = data["array"]
    normalized = processor.normalize(arr, method="percentile")

    band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3}

    # Detect water
    water_result = analyzer.detect_water(
        normalized, band_mapping=band_mapping, threshold=0.0
    )

    print(f"\nWater Detection Results:")
    print(f"  Water bodies found: {water_result['count']}")
    print(f"  Total water area: {water_result['total_area']:,} pixels")
    print(f"  Water coverage: {water_result['total_area'] / (512 * 512) * 100:.1f}%")

    # Display
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # RGB
    rgb = normalized[[2, 1, 0], :, :].transpose(1, 2, 0)
    for i in range(3):
        p_low, p_high = np.percentile(rgb[:, :, i], 2), np.percentile(rgb[:, :, i], 98)
        rgb[:, :, i] = np.clip((rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1)
    axes[0].imshow(np.clip(rgb, 0, 1))
    axes[0].set_title("RGB Composite")
    axes[0].axis("off")

    # NDWI
    ndwi = analyzer.compute_spectral_index(normalized, "ndwi", band_mapping)
    im1 = axes[1].imshow(ndwi, cmap="Blues", vmin=-1, vmax=1)
    axes[1].set_title("NDWI (Water Index)")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], shrink=0.8)

    # Water mask
    axes[2].imshow(water_result["water_mask"], cmap="Blues")
    axes[2].set_title(f"Water Mask ({water_result['count']} bodies)")
    axes[2].axis("off")

    plt.tight_layout()
    fig.savefig("./output/water_analysis.png", dpi=150, bbox_inches="tight")
    print(f"\nAnalysis saved to output/water_analysis.png")


if __name__ == "__main__":
    compare_indices()
    vegetation_analysis()
    water_analysis()

    print("\n" + "=" * 60)
    print("All spectral analyses complete!")
    print("=" * 60)
