"""
Example 1: Complete analysis workflow with synthetic data

This example demonstrates the full satellite analysis pipeline:
1. Generate synthetic satellite data
2. Preprocess the image
3. Compute spectral indices
4. Perform land cover classification
5. Detect buildings, water, and vegetation
6. Generate visualization and dashboard
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from satellite_analyzer.data_loader import DataLoader
from satellite_analyzer.preprocessing import Preprocessor
from satellite_analyzer.analysis import Analyzer
from satellite_analyzer.visualization import Visualizer


def main():
    print("=" * 60)
    print("Satellite Analyzer - Complete Workflow Example")
    print("=" * 60)

    # Initialize components
    loader = DataLoader(data_dir="./data")
    processor = Preprocessor()
    analyzer = Analyzer()
    viz = Visualizer(output_dir="./output")

    # Step 1: Generate synthetic satellite data
    print("\n[1/6] Generating synthetic satellite data...")
    data = loader.create_synthetic_data(
        width=512, height=512, bands=4, satellite_type="sentinel2"
    )
    print(f"  Shape: {data['shape']}")
    print(f"  Satellite type: {data['satellite_type']}")
    print(f"  Resolution: {data['config'].get('resolution', 10)}m")

    arr = data["array"]

    # Step 2: Preprocess
    print("\n[2/6] Preprocessing image...")

    # Normalize
    normalized = processor.normalize(arr, method="percentile")
    print("  - Normalized (percentile stretch)")

    # Atmospheric correction
    corrected = processor.atmospheric_correction(normalized, method="dark_object")
    print("  - Applied atmospheric correction (DOS1)")

    # Enhance contrast
    enhanced = processor.enhance_contrast(corrected, method="clahe")
    print("  - Enhanced contrast (CLAHE)")

    # Reduce noise
    denoised = processor.reduce_noise(enhanced, method="gaussian", sigma=0.5)
    print("  - Reduced noise (Gaussian)")

    # Step 3: Compute spectral indices
    print("\n[3/6] Computing spectral indices...")

    band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3}

    indices = ["ndvi", "ndwi", "ndbi", "evi"]
    for idx in indices:
        result = analyzer.compute_spectral_index(denoised, idx, band_mapping)
        print(f"  - {idx.upper()}: mean={result.mean():.4f}, std={result.std():.4f}")

        # Save index map
        viz.display_index_map(result, idx, save=True, filename=f"{idx}_example.png")
        print(f"    Saved to output/{idx}_example.png")

    # Step 4: Land cover classification
    print("\n[4/6] Classifying land cover...")
    lc_result = analyzer.classify_land_cover(
        denoised, n_classes=5, method="kmeans", band_mapping=band_mapping
    )
    print(f"  Classes: {len(lc_result['class_map'])}")
    for label, name in lc_result["class_map"].items():
        count = (lc_result["labels"] == label).sum()
        pct = count / lc_result["labels"].size * 100
        print(f"    {name}: {count:,} pixels ({pct:.1f}%)")

    viz.display_classification(
        lc_result["labels"],
        lc_result["class_map"],
        save=True,
        filename="classification_example.png",
    )
    print("  Saved to output/classification_example.png")

    # Step 5: Object detection
    print("\n[5/6] Detecting features...")

    # Buildings
    building_result = analyzer.detect_buildings(
        denoised, band_mapping=band_mapping, min_area=50
    )
    print(
        f"  Buildings: {building_result['count']} detected, "
        f"total area: {building_result['total_area']:,} pixels"
    )

    # Water
    water_result = analyzer.detect_water(denoised, band_mapping=band_mapping)
    print(
        f"  Water bodies: {water_result['count']} detected, "
        f"total area: {water_result['total_area']:,} pixels"
    )

    # Vegetation
    veg_result = analyzer.detect_vegetation(denoised, band_mapping=band_mapping)
    print(f"  Vegetation analysis:")
    for class_name, stats in veg_result["statistics"].items():
        print(
            f"    {class_name}: {stats['percentage']:.1f}% "
            f"(mean NDVI: {stats['mean_ndvi']:.3f})"
        )

    # Step 6: Generate visualizations
    print("\n[6/6] Generating visualizations...")

    # RGB composite
    viz.display_rgb(denoised, save=True, filename="rgb_example.png")
    print("  - RGB composite saved")

    # False color
    viz.display_false_color(
        denoised,
        bands=(3, 2, 1),
        band_labels=("NIR", "Red", "Green"),
        save=True,
        filename="false_color_example.png",
    )
    print("  - False color composite saved")

    # Individual bands
    viz.display_bands(
        denoised,
        band_names=["Blue", "Green", "Red", "NIR"],
        save=True,
        filename="bands_example.png",
    )
    print("  - Individual bands saved")

    # Dashboard
    results = {
        "vegetation": veg_result,
        "water": water_result,
        "buildings": building_result,
        "land_cover": lc_result,
    }

    viz.create_dashboard(denoised, results, save=True, filename="dashboard_example.png")
    print("  - Dashboard saved")

    # Export summary
    summary_path = viz.export_results_summary(results, "summary_example.txt")
    print(f"  - Summary exported to {summary_path}")

    print("\n" + "=" * 60)
    print("Workflow complete! Check the output/ directory for results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
