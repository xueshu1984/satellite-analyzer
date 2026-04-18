<div align="center">
  <img src="logo.svg" width="150" alt="Satellite Analyzer Logo">
  <h1>Satellite Analyzer 🛰️🔭</h1>
  <h3>Decode the Earth. From Space to Spectrum.</h3>
  <p>A comprehensive Python toolkit for processing, analyzing, and visualizing multi-spectral satellite imagery.</p>
  
  <p>
    <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python" alt="Python">
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
    <img src="https://img.shields.io/badge/Support-Sentinel%202%20%7C%20Landsat-orange" alt="Satellites">
  </p>
</div>

---

## ✨ Features

### 📡 Data Loading & Preprocessing
*   **Multi-Format Support**: Seamless handling of GeoTIFF, PNG, JPEG, and STAC assets.
*   **Atmospheric Correction**: Built-in DOS1 and empirical correction models.
*   **Image Enhancement**: Histogram equalization (CLAHE), gamma correction, and pan-sharpening.

### 🧪 Spectral Analysis
*   **Indices**: Compute NDVI, NDWI, NDBI, EVI, SAVI, NDMI, GNDVI, and LAI.
*   **Classification**: K-Means and MiniBatch K-Means for land cover mapping.
*   **Object Detection**: Automated detection of **buildings**, **water bodies**, and **vegetation**.

### 🌍 Interactive Visualization
*   **Map Integration**: Interactive HTML maps via Folium and Leafmap.
*   **Analysis Dashboard**: One-command generation of full spectral and spatial reports.
*   **Change Detection**: Pixel-based and ratio-based temporal analysis.

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/xueshu1984/satellite-analyzer.git
cd satellite-analyzer
pip install -r requirements.txt
```

### 2. Command Line Usage (CLI)
No coding required. Run analysis directly from your terminal:

```bash
# Generate synthetic test data
python cli.py data generate-synthetic -w 512 -h 512 -o data/test.tif

# Compute Spectral Indices
python cli.py analyze spectral data/test.tif -i ndvi ndwi ndbi

# Detect Water Bodies
python cli.py analyze water data/test.tif

# Generate Full Analysis Dashboard
python cli.py dashboard data/test.tif --full
```

### 3. Python API
Integrate into your own data pipelines:
```python
from satellite_analyzer import DataLoader, Preprocessor, Analyzer

loader = DataLoader()
analyzer = Analyzer()

# Load and Analyze
data = loader.load_geotiff("satellite.tif")
ndvi = analyzer.compute_spectral_index(data['array'], 'ndvi')
```

---

## 📊 Supported Indices

| Index | Full Name | Application |
| :--- | :--- | :--- |
| **NDVI** | Normalized Difference Vegetation Index | 🌿 Vegetation Health |
| **NDWI** | Normalized Difference Water Index | 💧 Water Detection |
| **NDBI** | Normalized Difference Built-up Index | 🏢 Urban/Built-up Areas |
| **EVI** | Enhanced Vegetation Index | 🌱 High-biomass regions |
| **SAVI** | Soil-Adjusted Vegetation Index | 🏜️ Sparse vegetation |

---

## 📁 Project Structure

```text
satellite-analyzer/
├── satellite_analyzer/   # Core logic
│   ├── data_loader.py    # IO & Synthetic data
│   ├── preprocessing.py  # Noise reduction & correction
│   ├── analysis.py       # Indices & Classification
│   └── visualization.py  # Maps & Dashboards
├── examples/             # Demo scripts
├── cli.py                # Command-line interface
└── requirements.txt      # Dependencies
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <strong>Made with ❤️ by xueshu1984</strong>
</div>
