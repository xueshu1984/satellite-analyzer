"""
Satellite Analyzer - Comprehensive Satellite Image Analysis Tool

A Python toolkit for satellite imagery analysis combining:
- Data loading and downloading (Sentinel, Landsat, custom)
- Image preprocessing and enhancement
- Spectral analysis (NDVI, NDWI, etc.)
- Object detection and segmentation
- Interactive visualization and mapping
"""

__version__ = "0.1.0"
__author__ = "Satellite Analyzer Team"

from .data_loader import DataLoader
from .preprocessing import Preprocessor
from .analysis import Analyzer
from .visualization import Visualizer

__all__ = ["DataLoader", "Preprocessor", "Analyzer", "Visualizer"]
