# Satellite Analyzer

Comprehensive satellite imagery analysis toolkit combining data loading, preprocessing, spectral analysis, object detection, and interactive visualization.

## Features

### Data Loading
- GeoTIFF and standard image formats (PNG, JPEG)
- STAC (SpatioTemporal Asset Catalog) interface
- Synthetic data generation for testing
- GeoTIFF export

### Preprocessing
- Normalization (minmax, percentile, z-score)
- Atmospheric correction (DOS1, empirical)
- Contrast enhancement (histogram equalization, CLAHE, gamma)
- Noise reduction (Gaussian, median, bilateral, NL-means)
- Image sharpening (unsharp mask, Laplacian)
- Cloud masking
- Pan-sharpening (Brovey transform)
- Resampling

### Analysis
- **Spectral Indices**: NDVI, NDWI, NDBI, EVI, SAVI, NDMI, GNDVI, LAI
- **Land Cover Classification**: K-means, MiniBatch K-means
- **Object Detection**:
  - Buildings (NDVI/NDBI-based)
  - Water bodies (NDWI-based)
  - Vegetation (NDVI classification)
- **Change Detection**: NDVI difference, pixel difference, image ratio
- **Image Segmentation**: SLIC, Felzenszwalb, Quickshift, Watershed
- **Feature Extraction**: Statistical, spectral, texture features

### Visualization
- RGB and false color composites
- Spectral index maps
- Classification overlays
- Interactive maps (Folium)
- Comprehensive analysis dashboards
- Result export (PNG, HTML, TXT)

## Installation

```bash
pip install -r requirements.txt
```

### Core Dependencies
- numpy, pandas, matplotlib, Pillow, OpenCV
- rasterio, geopandas, shapely, fiona, pyproj
- folium, leafmap
- scikit-learn, scikit-image
- click, tqdm, pyyaml

## Quick Start

### Generate Synthetic Data and Run Analysis

```bash
# Generate test data
python examples/workflow_example.py

# Or run spectral analysis examples
python examples/spectral_analysis.py
```

### CLI Usage

```bash
# Load and preview an image
python cli.py data load image.tif

# Generate synthetic data
python cli.py data generate-synthetic -w 512 -h 512 -o data/test.tif

# Compute spectral indices
python cli.py analyze spectral image.tif -i ndvi ndwi ndbi

# Classify land cover
python cli.py analyze classify image.tif -c 5

# Detect buildings
python cli.py analyze buildings image.tif

# Detect water bodies
python cli.py analyze water image.tif

# Preprocess images
python cli.py process normalize image.tif
python cli.py process enhance image.tif
python cli.py process denoise image.tif

# Generate full analysis dashboard
python cli.py dashboard image.tif --full

# Show help
python cli.py info
```

### Programmatic Usage

```python
from satellite_analyzer import DataLoader, Preprocessor, Analyzer, Visualizer

# Initialize
loader = DataLoader()
processor = Preprocessor()
analyzer = Analyzer()
viz = Visualizer(output_dir="./output")

# Load data
data = loader.load_geotiff("satellite.tif")
# or generate synthetic data
data = loader.create_synthetic_data(width=512, height=512, bands=4)

arr = data["array"]

# Preprocess
normalized = processor.normalize(arr, method="percentile")
enhanced = processor.enhance_contrast(normalized, method="clahe")
denoised = processor.reduce_noise(enhanced, method="gaussian")

# Analyze
ndvi = analyzer.compute_spectral_index(denoised, "ndvi")
lc = analyzer.classify_land_cover(denoised, n_classes=5)
buildings = analyzer.detect_buildings(denoised)
water = analyzer.detect_water(denoised)
vegetation = analyzer.detect_vegetation(denoised)

# Visualize
viz.display_rgb(denoised, save=True, filename="rgb.png")
viz.display_index_map(ndvi, "ndvi", save=True)
viz.display_classification(lc["labels"], lc["class_map"], save=True)
viz.create_dashboard(denoised, {"vegetation": vegetation, "water": water}, save=True)
```

## Project Structure

```
satellite-analyzer/
├── satellite_analyzer/
│   ├── __init__.py          # Package initialization
│   ├── data_loader.py       # Data loading and export
│   ├── preprocessing.py     # Image preprocessing
│   ├── analysis.py          # Analysis algorithms
│   └── visualization.py     # Visualization tools
├── examples/
│   ├── workflow_example.py  # Complete workflow example
│   └── spectral_analysis.py # Spectral analysis examples
├── tests/                   # Test files
├── data/                    # Input data
├── output/                  # Output results
├── cli.py                   # Command-line interface
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Supported Satellites

| Satellite | Bands | Resolution |
|-----------|-------|------------|
| Sentinel-2 | Blue, Green, Red, NIR | 10m |
| Landsat 8 | Blue, Green, Red, NIR | 30m |
| Landsat 9 | Blue, Green, Red, NIR | 30m |

## Spectral Indices

| Index | Formula | Application |
|-------|---------|-------------|
| NDVI | (NIR - Red) / (NIR + Red) | Vegetation health |
| NDWI | (Green - NIR) / (Green + NIR) | Water detection |
| NDBI | (SWIR - NIR) / (SWIR + NIR) | Built-up areas |
| EVI | 2.5 × (NIR - Red) / (NIR + 6×Red - 7.5×Blue + 1) | Enhanced vegetation |
| SAVI | (NIR - Red) / (NIR + Red + 0.5) × 1.5 | Soil-adjusted vegetation |
| NDMI | (NIR - SWIR) / (NIR + SWIR) | Moisture content |
| GNDVI | (NIR - Green) / (NIR + Green) | Green vegetation |
| LAI | 3.618 × EVI - 0.118 | Leaf area index |

## Examples

### Example 1: Complete Workflow
Run `examples/workflow_example.py` for a full demonstration of the analysis pipeline.

### Example 2: Spectral Analysis
Run `examples/spectral_analysis.py` for detailed spectral index comparison and analysis.

## License

MIT License
