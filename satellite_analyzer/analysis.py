"""
Analysis Module

Comprehensive satellite imagery analysis functions:
- Spectral indices (NDVI, NDWI, NDBI, etc.)
- Land cover classification
- Object detection (buildings, roads, water bodies)
- Change detection
- Segmentation
- Feature extraction
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
import cv2
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from skimage import measure, segmentation, feature, filters


class Analyzer:
    """Analyze satellite imagery for various features and patterns."""

    # Spectral index definitions
    SPECTRAL_INDICES = {
        "ndvi": {
            "formula": "(nir - red) / (nir + red)",
            "description": "Normalized Difference Vegetation Index",
        },
        "ndwi": {
            "formula": "(green - nir) / (green + nir)",
            "description": "Normalized Difference Water Index",
        },
        "ndbi": {
            "formula": "(swir - nir) / (swir + nir)",
            "description": "Normalized Difference Built-up Index",
        },
        "evi": {
            "formula": "2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)",
            "description": "Enhanced Vegetation Index",
        },
        "savi": {
            "formula": "(nir - red) / (nir + red + 0.5) * 1.5",
            "description": "Soil Adjusted Vegetation Index",
        },
        "ndmi": {
            "formula": "(nir - swir) / (nir + swir)",
            "description": "Normalized Difference Moisture Index",
        },
        "gndvi": {
            "formula": "(nir - green) / (nir + green)",
            "description": "Green Normalized Difference Vegetation Index",
        },
        "lai": {
            "formula": "3.618 * evi - 0.118",
            "description": "Leaf Area Index (estimated)",
        },
    }

    def __init__(self):
        self._analysis_results = {}

    def compute_spectral_index(
        self,
        data: np.ndarray,
        index: str,
        band_mapping: Optional[Dict[str, int]] = None,
    ) -> np.ndarray:
        """Compute a spectral index from satellite imagery.

        Args:
            data: Input array (bands, height, width)
            index: Index name (ndvi, ndwi, ndbi, evi, savi, ndmi, gndvi, lai)
            band_mapping: Custom band mapping {'red': 0, 'green': 1, 'nir': 2, ...}

        Returns:
            Computed index array
        """
        if band_mapping is None:
            # Default mapping for Sentinel-2 / Landsat
            band_mapping = {"blue": 0, "green": 1, "red": 2, "nir": 3, "swir": 4}

        def get_band(name):
            idx = band_mapping.get(name)
            if idx is not None and idx < data.shape[0]:
                return data[idx].astype(np.float32)
            raise ValueError(
                f"Band '{name}' not found in data. Available bands: {list(band_mapping.keys())}"
            )

        if index == "ndvi":
            nir, red = get_band("nir"), get_band("red")
            return (nir - red) / (nir + red + 1e-10)
        elif index == "ndwi":
            green, nir = get_band("green"), get_band("nir")
            return (green - nir) / (green + nir + 1e-10)
        elif index == "ndbi":
            swir, nir = get_band("swir"), get_band("nir")
            return (swir - nir) / (swir + nir + 1e-10)
        elif index == "evi":
            nir, red, blue = get_band("nir"), get_band("red"), get_band("blue")
            return 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + 1e-10)
        elif index == "savi":
            nir, red = get_band("nir"), get_band("red")
            return (nir - red) / (nir + red + 0.5) * 1.5
        elif index == "ndmi":
            nir, swir = get_band("nir"), get_band("swir")
            return (nir - swir) / (nir + swir + 1e-10)
        elif index == "gndvi":
            nir, green = get_band("nir"), get_band("green")
            return (nir - green) / (nir + green + 1e-10)
        elif index == "lai":
            evi = self.compute_spectral_index(data, "evi", band_mapping)
            return 3.618 * evi - 0.118
        else:
            raise ValueError(
                f"Unknown index: {index}. Available: {list(self.SPECTRAL_INDICES.keys())}"
            )

    def classify_land_cover(
        self,
        data: np.ndarray,
        n_classes: int = 5,
        method: str = "kmeans",
        band_mapping: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Classify land cover from satellite imagery.

        Args:
            data: Input array (bands, height, width)
            n_classes: Number of land cover classes
            method: Classification method ('kmeans', 'random_forest')
            band_mapping: Optional band mapping

        Returns:
            Dictionary with 'labels', 'centroids', 'class_map'
        """
        # Prepare data
        bands, height, width = data.shape
        pixels = data.reshape(bands, -1).T  # (pixels, bands)

        if method == "kmeans":
            kmeans = KMeans(n_clusters=n_classes, random_state=42, n_init=10)
            labels = kmeans.fit_predict(pixels)
            centroids = kmeans.cluster_centers_
        elif method == "minibatch_kmeans":
            kmeans = MiniBatchKMeans(
                n_clusters=n_classes, random_state=42, batch_size=1000
            )
            labels = kmeans.fit_predict(pixels)
            centroids = kmeans.cluster_centers_
        else:
            raise ValueError(f"Unknown method: {method}")

        # Reshape labels back to image dimensions
        label_image = labels.reshape(height, width)

        # Create simple class map based on NDVI values
        ndvi = self.compute_spectral_index(data, "ndvi", band_mapping)
        class_map = {}
        for i in range(n_classes):
            mask = label_image == i
            if mask.sum() > 0:
                mean_ndvi = ndvi[mask].mean()
                if mean_ndvi > 0.5:
                    class_map[i] = "Dense Vegetation"
                elif mean_ndvi > 0.3:
                    class_map[i] = "Sparse Vegetation"
                elif mean_ndvi > 0.1:
                    class_map[i] = "Bare Soil"
                elif mean_ndvi > 0:
                    class_map[i] = "Urban/Built-up"
                else:
                    class_map[i] = "Water"

        result = {
            "labels": label_image,
            "centroids": centroids,
            "class_map": class_map,
            "n_pixels": len(pixels),
            "method": method,
        }

        self._analysis_results["land_cover"] = result
        return result

    def detect_buildings(
        self,
        data: np.ndarray,
        band_mapping: Optional[Dict[str, int]] = None,
        min_area: int = 100,
    ) -> Dict[str, Any]:
        """Detect buildings in satellite imagery.

        Args:
            data: Input array (bands, height, width)
            band_mapping: Optional band mapping
            min_area: Minimum building area in pixels

        Returns:
            Dictionary with 'buildings', 'count', 'total_area'
        """
        # Buildings typically have:
        # - Low NDVI (not vegetation)
        # - High NDBI (built-up)
        # - Moderate brightness

        ndvi = self.compute_spectral_index(data, "ndvi", band_mapping)

        # 检查实际数据是否有 SWIR 波段
        has_swir = (
            band_mapping is not None
            and "swir" in band_mapping
            and band_mapping["swir"] < data.shape[0]
        )

        if has_swir:
            ndbi = self.compute_spectral_index(data, "ndbi", band_mapping)
            building_mask = (ndvi < 0.15) & (ndbi > 0)
        else:
            # Use brightness as proxy
            brightness = data.mean(axis=0)
            building_mask = (ndvi < 0.15) & (brightness > 0.3) & (brightness < 0.7)

        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        building_mask = cv2.morphologyEx(
            building_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel
        )
        building_mask = cv2.morphologyEx(building_mask, cv2.MORPH_OPEN, kernel)

        # Find connected components (individual buildings)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            building_mask, connectivity=8
        )

        # Filter by minimum area
        buildings = []
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                x, y, w, h = stats[i, :4]
                buildings.append(
                    {
                        "id": i,
                        "centroid": (int(centroids[i, 0]), int(centroids[i, 1])),
                        "bbox": (x, y, w, h),
                        "area": area,
                    }
                )

        result = {
            "buildings": buildings,
            "count": len(buildings),
            "total_area": sum(b["area"] for b in buildings),
            "mask": building_mask,
        }

        self._analysis_results["buildings"] = result
        return result

    def detect_water(
        self,
        data: np.ndarray,
        band_mapping: Optional[Dict[str, int]] = None,
        threshold: float = 0.0,
    ) -> Dict[str, Any]:
        """Detect water bodies using NDWI.

        Args:
            data: Input array (bands, height, width)
            band_mapping: Optional band mapping
            threshold: NDWI threshold for water detection

        Returns:
            Dictionary with 'water_mask', 'water_bodies', 'count'
        """
        ndwi = self.compute_spectral_index(data, "ndwi", band_mapping)
        water_mask = (ndwi > threshold).astype(np.uint8)

        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)

        # Find water bodies
        contours, _ = cv2.findContours(
            water_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        water_bodies = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area > 50:  # Filter small artifacts
                x, y, w, h = cv2.boundingRect(contour)
                water_bodies.append(
                    {"id": i, "area": area, "bbox": (x, y, w, h), "contour": contour}
                )

        result = {
            "water_mask": water_mask,
            "water_bodies": water_bodies,
            "count": len(water_bodies),
            "total_area": sum(wb["area"] for wb in water_bodies),
        }

        self._analysis_results["water"] = result
        return result

    def detect_vegetation(
        self,
        data: np.ndarray,
        band_mapping: Optional[Dict[str, int]] = None,
        thresholds: Dict[str, float] = None,
    ) -> Dict[str, Any]:
        """Detect and classify vegetation.

        Args:
            data: Input array (bands, height, width)
            band_mapping: Optional band mapping
            thresholds: NDVI thresholds for classification

        Returns:
            Dictionary with vegetation classification
        """
        if thresholds is None:
            thresholds = {
                "water": -0.1,
                "bare_soil": 0.1,
                "sparse_veg": 0.2,
                "dense_veg": 0.5,
            }

        ndvi = self.compute_spectral_index(data, "ndvi", band_mapping)

        # Classify vegetation density
        vegetation_class = np.zeros_like(ndvi, dtype=np.uint8)
        vegetation_class[ndvi <= thresholds["water"]] = 0  # Water/No vegetation
        vegetation_class[
            (ndvi > thresholds["water"]) & (ndvi <= thresholds["bare_soil"])
        ] = 1  # Bare soil
        vegetation_class[
            (ndvi > thresholds["bare_soil"]) & (ndvi <= thresholds["sparse_veg"])
        ] = 2  # Sparse
        vegetation_class[
            (ndvi > thresholds["sparse_veg"]) & (ndvi <= thresholds["dense_veg"])
        ] = 3  # Moderate
        vegetation_class[ndvi > thresholds["dense_veg"]] = 4  # Dense

        class_names = {
            0: "Water/Non-vegetated",
            1: "Bare Soil",
            2: "Sparse Vegetation",
            3: "Moderate Vegetation",
            4: "Dense Vegetation",
        }

        # Calculate statistics
        stats = {}
        for cls, name in class_names.items():
            mask = vegetation_class == cls
            stats[name] = {
                "count": int(mask.sum()),
                "percentage": float(mask.sum() / mask.size * 100),
                "mean_ndvi": float(ndvi[mask].mean()) if mask.sum() > 0 else 0,
            }

        result = {
            "classification": vegetation_class,
            "ndvi": ndvi,
            "class_names": class_names,
            "statistics": stats,
        }

        self._analysis_results["vegetation"] = result
        return result

    def detect_changes(
        self,
        data_before: np.ndarray,
        data_after: np.ndarray,
        method: str = "ndvi_diff",
        band_mapping: Optional[Dict[str, int]] = None,
        threshold: float = 0.15,
    ) -> Dict[str, Any]:
        """Detect changes between two satellite images.

        Args:
            data_before: Earlier image (bands, height, width)
            data_after: Later image (bands, height, width)
            method: Change detection method ('ndvi_diff', 'pixel_diff', 'image_ratio')
            band_mapping: Optional band mapping
            threshold: Change threshold

        Returns:
            Dictionary with change detection results
        """
        if method == "ndvi_diff":
            ndvi_before = self.compute_spectral_index(data_before, "ndvi", band_mapping)
            ndvi_after = self.compute_spectral_index(data_after, "ndvi", band_mapping)
            diff = ndvi_after - ndvi_before
            change_mask = np.abs(diff) > threshold

        elif method == "pixel_diff":
            diff = np.abs(
                data_after.astype(np.float32) - data_before.astype(np.float32)
            ).mean(axis=0)
            change_mask = diff > threshold

        elif method == "image_ratio":
            ratio = data_after.astype(np.float32) / (
                data_before.astype(np.float32) + 1e-10
            )
            diff = np.abs(ratio - 1.0).mean(axis=0)
            change_mask = diff > threshold

        else:
            raise ValueError(f"Unknown method: {method}")

        # Classify changes
        change_type = np.zeros_like(change_mask, dtype=np.uint8)
        if method == "ndvi_diff":
            change_type[diff > threshold] = 1  # Vegetation gain
            change_type[diff < -threshold] = 2  # Vegetation loss

        change_type_labels = {
            0: "No Change",
            1: "Vegetation Gain",
            2: "Vegetation Loss",
        }

        # Find change regions
        contours, _ = cv2.findContours(
            change_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        change_regions = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area > 20:
                change_regions.append({"id": i, "area": area, "contour": contour})

        result = {
            "diff": diff,
            "change_mask": change_mask,
            "change_type": change_type,
            "change_labels": change_type_labels,
            "change_regions": change_regions,
            "total_changed": int(change_mask.sum()),
            "change_percentage": float(change_mask.sum() / change_mask.size * 100),
        }

        self._analysis_results["changes"] = result
        return result

    def segment_image(
        self,
        data: np.ndarray,
        method: str = "slic",
        n_segments: int = 100,
        compactness: float = 10.0,
    ) -> Dict[str, Any]:
        """Segment satellite imagery into superpixels.

        Args:
            data: Input array (bands, height, width) or (height, width, bands)
            method: Segmentation method ('slic', 'felzenszwalb', 'quickshift', 'watershed')
            n_segments: Number of segments (for SLIC)
            compactness: Compactness parameter (for SLIC)

        Returns:
            Dictionary with segmentation results
        """
        # Ensure correct shape for skimage (height, width, bands)
        if data.ndim == 3 and data.shape[0] < 10:
            # Convert (bands, height, width) to (height, width, bands)
            img = np.moveaxis(data, 0, -1)
        else:
            img = data

        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)

        if method == "slic":
            segments = segmentation.slic(
                img, n_segments=n_segments, compactness=compactness, start_label=1
            )
        elif method == "felzenszwalb":
            segments = segmentation.felzenszwalb(img, scale=100, sigma=0.5, min_size=50)
        elif method == "quickshift":
            segments = segmentation.quickshift(
                img, kernel_size=3, max_dist=6, ratio=0.5
            )
        elif method == "watershed":
            # Use gradient-based watershed
            gradient = filters.sobel(
                cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            )
            markers = np.zeros_like(gradient, dtype=np.int32)
            markers[gradient < 0.1] = 1
            markers[gradient > 0.5] = 2
            segments = segmentation.watershed(gradient, markers)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Calculate segment statistics
        n_segments = segments.max()
        segment_stats = []
        for i in range(1, n_segments + 1):
            mask = segments == i
            segment_stats.append(
                {"id": i, "area": int(mask.sum()), "centroid": measure.centroid(mask)}
            )

        result = {
            "segments": segments,
            "n_segments": n_segments,
            "segment_stats": segment_stats,
            "method": method,
        }

        self._analysis_results["segmentation"] = result
        return result

    def extract_features(
        self, data: np.ndarray, band_mapping: Optional[Dict[str, int]] = None
    ) -> Dict[str, Any]:
        """Extract comprehensive features from satellite imagery.

        Args:
            data: Input array (bands, height, width)
            band_mapping: Optional band mapping

        Returns:
            Dictionary with extracted features
        """
        features = {}

        # Basic statistics per band
        for i in range(data.shape[0]):
            band = data[i]
            features[f"band_{i}"] = {
                "mean": float(band.mean()),
                "std": float(band.std()),
                "min": float(band.min()),
                "max": float(band.max()),
                "median": float(np.median(band)),
            }

        # Spectral indices
        try:
            features["ndvi"] = {
                "mean": float(
                    self.compute_spectral_index(data, "ndvi", band_mapping).mean()
                ),
                "std": float(
                    self.compute_spectral_index(data, "ndvi", band_mapping).std()
                ),
            }
        except:
            pass

        try:
            features["ndwi"] = {
                "mean": float(
                    self.compute_spectral_index(data, "ndwi", band_mapping).mean()
                ),
            }
        except:
            pass

        # Texture features (using first 3 bands as RGB)
        if data.shape[0] >= 3:
            gray = data[0] * 0.299 + data[1] * 0.587 + data[2] * 0.114
            features["texture"] = {
                "contrast": float(
                    feature.graycomatrix(
                        (gray * 255).astype(np.uint8),
                        [1],
                        [0],
                        levels=256,
                        symmetric=True,
                        normed=True,
                    ).mean()
                ),
                "homogeneity": float(filters.gabor(gray, frequency=0.1)[0].mean()),
            }

        self._analysis_results["features"] = features
        return features

    def get_results(self) -> Dict[str, Any]:
        """Get all analysis results."""
        return self._analysis_results.copy()

    def clear_results(self):
        """Clear analysis results."""
        self._analysis_results = {}
