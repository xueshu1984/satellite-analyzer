"""
CLI entry point for Satellite Analyzer
"""

import sys
import click
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from satellite_analyzer.data_loader import DataLoader
from satellite_analyzer.preprocessing import Preprocessor
from satellite_analyzer.analysis import Analyzer
from satellite_analyzer.visualization import Visualizer


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Satellite Analyzer - Comprehensive Satellite Image Analysis Tool

    A toolkit for satellite imagery analysis combining data loading,
    preprocessing, spectral analysis, object detection, and visualization.
    """
    pass


@cli.group()
def data():
    """Data loading and management commands."""
    pass


@data.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--bands", "-b", multiple=True, type=int, help="Band indices to load")
@click.option("--output-dir", "-o", default="./output", help="Output directory")
def load(filepath, bands, output_dir):
    """Load a satellite image file."""
    loader = DataLoader(data_dir=Path(filepath).parent)
    viz = Visualizer(output_dir=output_dir)

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        click.echo(f"Loading GeoTIFF: {filepath}")
        result = loader.load_geotiff(filepath, list(bands) if bands else None)
    else:
        click.echo(f"Loading image: {filepath}")
        result = loader.load_image(filepath)

    click.echo(f"Shape: {result['shape']}")
    click.echo(f"Dtype: {result['dtype']}")

    if "crs" in result and result["crs"]:
        click.echo(f"CRS: {result['crs']}")

    # Save RGB preview
    fig = viz.display_rgb(result["array"], save=True, filename="preview.png")
    click.echo(f"Preview saved to {output_dir}/preview.png")


@data.command()
@click.option("--width", "-w", default=512, help="Image width")
@click.option("--height", "-h", default=512, help="Image height")
@click.option("--bands", "-b", default=4, help="Number of bands")
@click.option("--satellite", "-s", default="sentinel2", help="Satellite type")
@click.option("--output", "-o", default="./data/synthetic.tif", help="Output file")
def generate_synthetic(width, height, bands, satellite, output):
    """Generate synthetic satellite data for testing."""
    loader = DataLoader()
    data = loader.create_synthetic_data(width, height, bands, satellite)

    loader.save_array_as_geotiff(data["array"], output)
    click.echo(f"Synthetic data saved to {output}")
    click.echo(f"Shape: {data['shape']}")
    click.echo(f"Satellite type: {satellite}")


@cli.group()
def analyze():
    """Analysis commands."""
    pass


@analyze.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option(
    "--index",
    "-i",
    multiple=True,
    default=["ndvi"],
    type=click.Choice(["ndvi", "ndwi", "ndbi", "evi", "savi", "ndmi", "gndvi"]),
    help="Spectral indices to compute",
)
@click.option("--output-dir", "-o", default="./output", help="Output directory")
def spectral(filepath, index, output_dir):
    """Compute spectral indices."""
    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir=output_dir)

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    arr = data["array"]

    for idx in index:
        click.echo(f"Computing {idx.upper()}...")
        result = analyzer.compute_spectral_index(arr, idx)

        fig = viz.display_index_map(result, idx, save=True, filename=f"{idx}.png")
        click.echo(f"  Saved to {output_dir}/{idx}.png")
        click.echo(f"  Mean: {result.mean():.4f}, Std: {result.std():.4f}")


@analyze.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--classes", "-c", default=5, help="Number of land cover classes")
@click.option(
    "--method",
    "-m",
    default="kmeans",
    type=click.Choice(["kmeans", "minibatch_kmeans"]),
    help="Classification method",
)
@click.option("--output-dir", "-o", default="./output", help="Output directory")
def classify(filepath, classes, method, output_dir):
    """Classify land cover from satellite imagery."""
    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir=output_dir)

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo(f"Classifying land cover ({classes} classes, {method})...")
    result = analyzer.classify_land_cover(data["array"], classes, method)

    click.echo(f"Classification results:")
    for label, name in result["class_map"].items():
        count = (result["labels"] == label).sum()
        pct = count / result["labels"].size * 100
        click.echo(f"  {name}: {count:,} pixels ({pct:.1f}%)")

    fig = viz.display_classification(
        result["labels"], result["class_map"], save=True, filename="classification.png"
    )
    click.echo(f"Classification map saved to {output_dir}/classification.png")


@analyze.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--min-area", "-a", default=100, help="Minimum building area in pixels")
@click.option("--output-dir", "-o", default="./output", help="Output directory")
def buildings(filepath, min_area, output_dir):
    """Detect buildings in satellite imagery."""
    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir=output_dir)

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo(f"Detecting buildings (min area: {min_area} pixels)...")
    result = analyzer.detect_buildings(data["array"], min_area=min_area)

    click.echo(f"Buildings detected: {result['count']}")
    click.echo(f"Total building area: {result['total_area']:,} pixels")

    if "mask" in result:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        ax.imshow(result["mask"], cmap="Reds")
        ax.set_title(f"Buildings: {result['count']} detected")
        ax.axis("off")
        fig.savefig(f"{output_dir}/buildings.png", dpi=150, bbox_inches="tight")
        click.echo(f"Building mask saved to {output_dir}/buildings.png")


@analyze.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--output-dir", "-o", default="./output", help="Output directory")
def water(filepath, output_dir):
    """Detect water bodies."""
    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir=output_dir)

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo("Detecting water bodies...")
    result = analyzer.detect_water(data["array"])

    click.echo(f"Water bodies detected: {result['count']}")
    click.echo(f"Total water area: {result['total_area']:,} pixels")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    rgb = data["array"][[2, 1, 0], :, :].transpose(1, 2, 0).astype(np.float32)
    for i in range(3):
        p_low, p_high = np.percentile(rgb[:, :, i], 2), np.percentile(rgb[:, :, i], 98)
        rgb[:, :, i] = np.clip((rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1)
    ax1.imshow(np.clip(rgb, 0, 1))
    ax1.set_title("RGB")
    ax1.axis("off")

    ax2.imshow(result["water_mask"], cmap="Blues")
    ax2.set_title(f"Water: {result['count']} bodies")
    ax2.axis("off")

    fig.savefig(f"{output_dir}/water.png", dpi=150, bbox_inches="tight")
    click.echo(f"Water detection saved to {output_dir}/water.png")


@cli.group()
def process():
    """Preprocessing commands."""
    pass


@process.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option(
    "--method",
    "-m",
    default="percentile",
    type=click.Choice(["minmax", "percentile", "zscore"]),
    help="Normalization method",
)
@click.option("--output", "-o", default="./output/normalized.tif", help="Output file")
def normalize(filepath, method, output):
    """Normalize satellite imagery."""
    loader = DataLoader()
    processor = Preprocessor()

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo(f"Normalizing with {method} method...")
    result = processor.normalize(data["array"], method)

    loader.save_array_as_geotiff(result, output)
    click.echo(f"Normalized data saved to {output}")


@process.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option(
    "--method",
    "-m",
    default="clahe",
    type=click.Choice(["histogram_equalization", "clahe", "gamma"]),
    help="Contrast enhancement method",
)
@click.option("--output", "-o", default="./output/enhanced.tif", help="Output file")
def enhance(filepath, method, output):
    """Enhance image contrast."""
    loader = DataLoader()
    processor = Preprocessor()

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo(f"Enhancing contrast with {method}...")
    result = processor.enhance_contrast(data["array"], method)

    loader.save_array_as_geotiff(result, output)
    click.echo(f"Enhanced data saved to {output}")


@process.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option(
    "--method",
    "-m",
    default="gaussian",
    type=click.Choice(["gaussian", "median", "bilateral", "nlmeans"]),
    help="Denoising method",
)
@click.option("--output", "-o", default="./output/denoised.tif", help="Output file")
def denoise(filepath, method, output):
    """Reduce noise in satellite imagery."""
    loader = DataLoader()
    processor = Preprocessor()

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo(f"Denoising with {method}...")
    result = processor.reduce_noise(data["array"], method)

    loader.save_array_as_geotiff(result, output)
    click.echo(f"Denoised data saved to {output}")


@cli.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--output-dir", "-o", default="./output", help="Output directory")
@click.option("--full", "-f", is_flag=True, help="Generate full dashboard")
def dashboard(filepath, output_dir, full):
    """Generate analysis dashboard."""
    import matplotlib.pyplot as plt
    import numpy as np

    loader = DataLoader()
    analyzer = Analyzer()
    viz = Visualizer(output_dir=output_dir)

    ext = Path(filepath).suffix.lower()
    if ext in [".tif", ".tiff"]:
        data = loader.load_geotiff(filepath)
    else:
        data = loader.load_image(filepath)

    click.echo("Running comprehensive analysis...")

    # Run all analyses
    click.echo("  Computing vegetation analysis...")
    veg_result = analyzer.detect_vegetation(data["array"])

    click.echo("  Detecting water bodies...")
    water_result = analyzer.detect_water(data["array"])

    click.echo("  Detecting buildings...")
    building_result = analyzer.detect_buildings(data["array"])

    click.echo("  Classifying land cover...")
    lc_result = analyzer.classify_land_cover(data["array"])

    # Compile results
    results = {
        "vegetation": veg_result,
        "water": water_result,
        "buildings": building_result,
        "land_cover": lc_result,
    }

    if full:
        click.echo("Generating full dashboard...")
        fig = viz.create_dashboard(
            data["array"], results, save=True, filename="dashboard.png"
        )
        click.echo(f"Dashboard saved to {output_dir}/dashboard.png")

    # Export summary
    summary_path = viz.export_results_summary(results)
    click.echo(f"Summary saved to {summary_path}")

    # Print summary
    click.echo("\n" + "=" * 50)
    click.echo("ANALYSIS SUMMARY")
    click.echo("=" * 50)
    for category, data in results.items():
        click.echo(f"\n{category.upper()}:")
        for key, value in data.items():
            if key not in [
                "mask",
                "labels",
                "segments",
                "contour",
                "ndvi",
                "classification",
                "diff",
                "centroids",
            ]:
                click.echo(f"  {key}: {value}")


@cli.command()
def info():
    """Show tool information and available commands."""
    click.echo("""
Satellite Analyzer v0.1.0
=========================

A comprehensive toolkit for satellite imagery analysis.

Features:
  - Data loading (GeoTIFF, PNG, JPEG, STAC)
  - Preprocessing (normalization, enhancement, denoising)
  - Spectral analysis (NDVI, NDWI, NDBI, EVI, SAVI, etc.)
  - Object detection (buildings, water, vegetation)
  - Land cover classification
  - Change detection
  - Interactive visualization
  - Dashboard generation

Usage Examples:
  satellite-analyzer data load image.tif
  satellite-analyzer analyze spectral image.tif -i ndvi ndwi
  satellite-analyzer analyze classify image.tif -c 5
  satellite-analyzer dashboard image.tif --full
  satellite-analyzer process normalize image.tif
""")


if __name__ == "__main__":
    cli()
