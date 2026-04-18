"""
Tests for Satellite Analyzer
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from satellite_analyzer.data_loader import DataLoader
from satellite_analyzer.preprocessing import Preprocessor
from satellite_analyzer.analysis import Analyzer
from satellite_analyzer.visualization import Visualizer


def test_data_loader():
    """Test data loading functionality."""
    print("Testing DataLoader...")
    loader = DataLoader(data_dir="./data")

    # Test synthetic data generation
    data = loader.create_synthetic_data(
        width=128, height=128, bands=4, satellite_type="sentinel2"
    )
    assert data["array"].shape == (4, 128, 128), (
        f"Expected shape (4, 128, 128), got {data['shape']}"
    )
    assert data["array"].dtype == np.float32
    assert data["satellite_type"] == "sentinel2"
    print("  [OK] Synthetic data generation")

    # Test data storage
    assert "synthetic" in loader.list_loaded_data()
    print("  [OK] Data storage")

    # Test loaded data retrieval
    retrieved = loader.get_loaded_data("synthetic")
    assert retrieved == data
    print("  [OK] Data retrieval")

    print("  DataLoader tests passed!\n")


def test_preprocessor():
    """Test preprocessing functionality."""
    print("Testing Preprocessor...")
    processor = Preprocessor()

    # Create test data
    np.random.seed(42)
    test_data = np.random.rand(4, 64, 64).astype(np.float32)

    # Test normalization
    normalized = processor.normalize(test_data, method="minmax")
    assert normalized.min() >= 0 and normalized.max() <= 1
    print("  [OK] MinMax normalization")

    normalized = processor.normalize(test_data, method="percentile")
    assert normalized.min() >= 0 and normalized.max() <= 1
    print("  [OK] Percentile normalization")

    normalized = processor.normalize(test_data, method="zscore")
    assert abs(normalized.mean()) < 1.0  # Should be approximately zero
    print("  [OK] Z-score normalization")

    # Test atmospheric correction
    corrected = processor.atmospheric_correction(test_data, method="dark_object")
    assert corrected.shape == test_data.shape
    print("  [OK] Atmospheric correction")

    # Test contrast enhancement
    enhanced = processor.enhance_contrast(test_data, method="clahe")
    assert enhanced.shape == test_data.shape
    print("  [OK] Contrast enhancement")

    # Test noise reduction
    denoised = processor.reduce_noise(test_data, method="gaussian", sigma=1.0)
    assert denoised.shape == test_data.shape
    print("  [OK] Noise reduction")

    # Test sharpening
    sharpened = processor.sharpen(test_data, method="unsharp_mask")
    assert sharpened.shape == test_data.shape
    print("  [OK] Sharpening")

    # Test cloud mask
    cloud_mask = processor.cloud_mask(test_data, threshold=0.5)
    assert cloud_mask.shape == test_data.shape[1:]
    assert cloud_mask.dtype == np.uint8
    print("  [OK] Cloud masking")

    # Test resampling
    resampled = processor.resample(test_data, scale_factor=0.5)
    assert resampled.shape[1:] == (32, 32)
    print("  [OK] Resampling")

    # Test processing log
    assert len(processor.get_processing_log()) > 0
    print("  [OK] Processing log")

    print("  Preprocessor tests passed!\n")


def test_analyzer():
    """Test analysis functionality."""
    print("Testing Analyzer...")
    analyzer = Analyzer()

    # Create test data with known characteristics
    loader = DataLoader()
    data = loader.create_synthetic_data(width=128, height=128, bands=4)
    arr = data["array"]

    band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3}

    # Test spectral indices
    ndvi = analyzer.compute_spectral_index(arr, "ndvi", band_mapping)
    assert ndvi.shape == (128, 128)
    assert ndvi.min() >= -1 and ndvi.max() <= 1
    print("  [OK] NDVI computation")

    ndwi = analyzer.compute_spectral_index(arr, "ndwi", band_mapping)
    assert ndwi.shape == (128, 128)
    print("  [OK] NDWI computation")

    # NDBI requires SWIR band (band index 4), use 5-band data
    data_5band = loader.create_synthetic_data(width=128, height=128, bands=5)
    band_mapping_5 = {"blue": 0, "green": 1, "red": 2, "nir": 3, "swir": 4}
    ndbi = analyzer.compute_spectral_index(data_5band["array"], "ndbi", band_mapping_5)
    assert ndbi.shape == (128, 128)
    print("  [OK] NDBI computation")

    evi = analyzer.compute_spectral_index(arr, "evi", band_mapping)
    print("  [OK] EVI computation")

    # Test land cover classification
    lc_result = analyzer.classify_land_cover(
        arr, n_classes=5, band_mapping=band_mapping
    )
    assert lc_result["labels"].shape == (128, 128)
    assert len(lc_result["class_map"]) == 5
    print("  [OK] Land cover classification")

    # Test building detection
    building_result = analyzer.detect_buildings(
        arr, band_mapping=band_mapping, min_area=10
    )
    assert "count" in building_result
    assert "buildings" in building_result
    print("  [OK] Building detection")

    # Test water detection
    water_result = analyzer.detect_water(arr, band_mapping=band_mapping)
    assert "count" in water_result
    assert "water_mask" in water_result
    print("  [OK] Water detection")

    # Test vegetation detection
    veg_result = analyzer.detect_vegetation(arr, band_mapping=band_mapping)
    assert "classification" in veg_result
    assert "statistics" in veg_result
    print("  [OK] Vegetation detection")

    # Test change detection
    data2 = loader.create_synthetic_data(width=128, height=128, bands=4)
    change_result = analyzer.detect_changes(
        arr, data2["array"], band_mapping=band_mapping
    )
    assert "change_mask" in change_result
    assert "change_percentage" in change_result
    print("  [OK] Change detection")

    # Test segmentation
    seg_result = analyzer.segment_image(arr, method="slic", n_segments=50)
    assert "segments" in seg_result
    assert seg_result["n_segments"] > 0
    print("  [OK] Image segmentation")

    # Test feature extraction
    features = analyzer.extract_features(arr, band_mapping=band_mapping)
    assert "band_0" in features
    print("  [OK] Feature extraction")

    print("  Analyzer tests passed!\n")


def test_visualizer():
    """Test visualization functionality."""
    print("Testing Visualizer...")
    viz = Visualizer(output_dir="./output")

    # Create test data
    loader = DataLoader()
    data = loader.create_synthetic_data(width=128, height=128, bands=4)
    arr = data["array"]

    # Test RGB display
    fig = viz.display_rgb(arr, save=True, filename="test_rgb.png")
    assert fig is not None
    print("  [OK] RGB display")

    # Test false color
    fig = viz.display_false_color(arr, save=True, filename="test_false_color.png")
    assert fig is not None
    print("  [OK] False color display")

    # Test index map
    analyzer = Analyzer()
    band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3}
    ndvi = analyzer.compute_spectral_index(arr, "ndvi", band_mapping)
    fig = viz.display_index_map(ndvi, "ndvi", save=True, filename="test_ndvi.png")
    assert fig is not None
    print("  [OK] Index map display")

    # Test band display
    fig = viz.display_bands(arr, save=True, filename="test_bands.png")
    assert fig is not None
    print("  [OK] Band display")

    # Test classification display
    lc_result = analyzer.classify_land_cover(arr, n_classes=5)
    fig = viz.display_classification(
        lc_result["labels"],
        lc_result["class_map"],
        save=True,
        filename="test_classification.png",
    )
    assert fig is not None
    print("  [OK] Classification display")

    # Test export summary
    results = {"test": {"key": "value", "number": 42}}
    summary_path = viz.export_results_summary(results, "test_summary.txt")
    assert Path(summary_path).exists()
    print("  [OK] Results export")

    print("  Visualizer tests passed!\n")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Satellite Analyzer - Test Suite")
    print("=" * 60 + "\n")

    test_data_loader()
    test_preprocessor()
    test_analyzer()
    test_visualizer()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
