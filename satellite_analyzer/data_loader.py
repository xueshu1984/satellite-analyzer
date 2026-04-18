"""
Data Loader Module

Handles loading and downloading satellite imagery from various sources:
- Local files (GeoTIFF, PNG, JPEG)
- Sentinel Hub API
- Google Earth Engine
- STAC catalogs
"""

import os
import numpy as np
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple
import requests

try:
    import rasterio
    from rasterio.transform import Affine

    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import cv2
import json


class DataLoader:
    """Load satellite imagery from various sources."""

    # Standard band configurations for common satellites
    SATELLITE_CONFIGS = {
        "sentinel2": {
            "bands": ["B02", "B03", "B04", "B08"],  # RGB + NIR
            "band_indices": {"B02": 0, "B03": 1, "B04": 2, "B08": 3},
            "resolution": 10,  # meters
            "description": "Sentinel-2 MSI",
        },
        "landsat8": {
            "bands": ["B2", "B3", "B4", "B5"],  # RGB + NIR
            "band_indices": {"B2": 0, "B3": 1, "B4": 2, "B5": 3},
            "resolution": 30,
            "description": "Landsat 8 OLI",
        },
        "landsat9": {
            "bands": ["B2", "B3", "B4", "B5"],
            "band_indices": {"B2": 0, "B3": 1, "B4": 2, "B5": 3},
            "resolution": 30,
            "description": "Landsat 9 OLI-2",
        },
    }

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_data = {}

    def load_geotiff(
        self, filepath: str, bands: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """Load a GeoTIFF file with metadata.

        Args:
            filepath: Path to the GeoTIFF file
            bands: Optional list of band indices to load (0-based)

        Returns:
            Dictionary with 'array', 'transform', 'crs', 'meta' keys
        """
        if not HAS_RASTERIO:
            raise ImportError(
                "rasterio is required for GeoTIFF loading. Install with: pip install rasterio"
            )

        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        with rasterio.open(filepath) as src:
            meta = src.meta.copy()
            transform = src.transform
            crs = src.crs

            if bands:
                data = src.read(bands)
            else:
                data = src.read()

        result = {
            "array": data,
            "transform": transform,
            "crs": str(crs) if crs else None,
            "meta": meta,
            "shape": data.shape,
            "dtype": str(data.dtype),
        }

        self._loaded_data[filepath.name] = result
        return result

    def load_image(self, filepath: str) -> Dict[str, Any]:
        """Load a standard image file (PNG, JPEG, etc.).

        Args:
            filepath: Path to the image file

        Returns:
            Dictionary with 'array', 'shape', 'dtype' keys
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        # Try OpenCV first (handles more formats)
        img = cv2.imread(str(filepath), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not read image: {filepath}")

        # Convert BGR to RGB for 3-channel images
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = {
            "array": img,
            "shape": img.shape,
            "dtype": str(img.dtype),
            "filepath": str(filepath),
        }

        self._loaded_data[filepath.name] = result
        return result

    def load_from_stac(self, stac_url: str, **kwargs) -> Dict[str, Any]:
        """Load data from a STAC (SpatioTemporal Asset Catalog) endpoint.

        Args:
            stac_url: STAC API URL or item URL
            **kwargs: Additional parameters

        Returns:
            Dictionary with loaded data and metadata
        """
        response = requests.get(stac_url)
        response.raise_for_status()
        stac_item = response.json()

        assets = stac_item.get("assets", {})
        result = {
            "stac_item": stac_item,
            "assets": list(assets.keys()),
            "bbox": stac_item.get("bbox"),
            "datetime": stac_item.get("properties", {}).get("datetime"),
            "download_urls": {k: v.get("href") for k, v in assets.items()},
        }

        return result

    def create_synthetic_data(
        self,
        width: int = 512,
        height: int = 512,
        bands: int = 4,
        satellite_type: str = "sentinel2",
    ) -> Dict[str, Any]:
        """Create synthetic satellite data for testing.

        Args:
            width: Image width in pixels
            height: Image height in pixels
            bands: Number of spectral bands
            satellite_type: Satellite type configuration to use

        Returns:
            Dictionary with synthetic data array and metadata
        """
        config = self.SATELLITE_CONFIGS.get(satellite_type, {})

        # Create realistic-looking synthetic data
        np.random.seed(42)

        # Base terrain patterns
        base = np.random.rand(height, width).astype(np.float32)

        # Add some structure (fields, urban areas, water)
        data = np.zeros((bands, height, width), dtype=np.float32)

        for i in range(bands):
            # Create varied patterns per band
            noise = np.random.rand(height, width).astype(np.float32) * 0.3
            pattern = np.sin(base * 10 + i) * 0.3 + 0.5
            data[i] = np.clip(pattern + noise, 0, 1)

        # Add some "features"
        # Circular "field"
        cy, cx = height // 3, width // 3
        y, x = np.ogrid[:height, :width]
        mask = ((y - cy) ** 2 + (x - cx) ** 2) < (50**2)
        for i in range(bands):
            if i == 3:  # NIR band - high for vegetation
                data[i, mask] = 0.8 + np.random.rand(mask.sum()) * 0.1
            else:
                data[i, mask] = 0.2 + np.random.rand(mask.sum()) * 0.1

        # Rectangular "urban area"
        data[:, height // 2 :, width // 2 :] += 0.2
        data[:, height // 2 :, width // 2 :] = np.clip(
            data[:, height // 2 :, width // 2 :], 0, 1
        )

        result = {
            "array": data,
            "shape": data.shape,
            "dtype": str(data.dtype),
            "satellite_type": satellite_type,
            "config": config,
            "synthetic": True,
            "bounds": {
                "left": 0,
                "bottom": 0,
                "right": width * config.get("resolution", 10),
                "top": height * config.get("resolution", 10),
            },
        }

        self._loaded_data["synthetic"] = result
        return result

    def save_array_as_geotiff(
        self,
        data: np.ndarray,
        output_path: str,
        transform: Optional[Any] = None,
        crs: Optional[str] = None,
    ) -> str:
        """Save a numpy array as a GeoTIFF file.

        Args:
            data: Array to save (bands, height, width)
            output_path: Output file path
            transform: Rasterio transform object
            crs: Coordinate reference system string

        Returns:
            Path to saved file
        """
        if not HAS_RASTERIO:
            raise ImportError("rasterio is required for GeoTIFF saving.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if len(data.shape) == 2:
            data = data[np.newaxis, :, :]

        count, height, width = data.shape

        meta = {
            "driver": "GTiff",
            "dtype": "float32",
            "width": width,
            "height": height,
            "count": count,
            "crs": crs or "EPSG:4326",
            "transform": transform or Affine.identity(),
            "compress": "lzw",
        }

        with rasterio.open(output_path, "w", **meta) as dst:
            dst.write(data.astype(np.float32))

        return str(output_path)

    def get_loaded_data(
        self, name: Optional[str] = None
    ) -> Union[Dict, Dict[str, Dict]]:
        """Get previously loaded data.

        Args:
            name: Name of loaded data, or None for all

        Returns:
            Loaded data dictionary
        """
        if name:
            return self._loaded_data.get(name, {})
        return self._loaded_data.copy()

    def list_loaded_data(self) -> List[str]:
        """List names of loaded data."""
        return list(self._loaded_data.keys())
