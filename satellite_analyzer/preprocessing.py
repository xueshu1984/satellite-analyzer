"""
Preprocessing Module

Image preprocessing and enhancement functions for satellite imagery:
- Atmospheric correction
- Radiometric calibration
- Image enhancement (contrast, sharpening)
- Noise reduction
- Cloud masking
- Image registration and alignment
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
import cv2
from scipy import ndimage
from skimage import exposure, restoration, filters


class Preprocessor:
    """Preprocess and enhance satellite imagery."""

    def __init__(self):
        self._processing_log = []

    def normalize(
        self,
        data: np.ndarray,
        method: str = "minmax",
        percentiles: Tuple[float, float] = (2, 98),
    ) -> np.ndarray:
        """Normalize image values to [0, 1] range.

        Args:
            data: Input array (bands, height, width) or (height, width, bands)
            method: Normalization method ('minmax', 'percentile', 'zscore')
            percentiles: Lower and upper percentiles for clipping

        Returns:
            Normalized array
        """
        result = data.copy().astype(np.float32)

        if method == "minmax":
            min_val = result.min()
            max_val = result.max()
            if max_val - min_val > 0:
                result = (result - min_val) / (max_val - min_val)
            else:
                result = result - min_val

        elif method == "percentile":
            lower = np.percentile(result, percentiles[0])
            upper = np.percentile(result, percentiles[1])
            result = np.clip(result, lower, upper)
            if upper - lower > 0:
                result = (result - lower) / (upper - lower)
            else:
                result = result - lower

        elif method == "zscore":
            mean = result.mean()
            std = result.std()
            if std > 0:
                result = (result - mean) / std
            else:
                result = result - mean

        self._processing_log.append(f"Normalized using {method}")
        return result

    def atmospheric_correction(
        self,
        data: np.ndarray,
        method: str = "dark_object",
        satellite_type: str = "sentinel2",
    ) -> np.ndarray:
        """Apply atmospheric correction.

        Args:
            data: Input array (bands, height, width)
            method: Correction method ('dark_object', 'simple')
            satellite_type: Satellite type for band-specific correction

        Returns:
            Atmospherically corrected array
        """
        result = data.copy().astype(np.float32)

        if method == "dark_object":
            # Dark Object Subtraction (DOS1)
            # Assume darkest pixels represent atmospheric path radiance
            for i in range(result.shape[0]):
                band_min = np.percentile(result[i], 1)
                result[i] = np.maximum(result[i] - band_min, 0)

        elif method == "simple":
            # Simple empirical correction
            for i in range(result.shape[0]):
                band_mean = result[i].mean()
                band_std = result[i].std()
                result[i] = (result[i] - band_mean) / (band_std + 1e-10)
                result[i] = (result[i] - result[i].min()) / (
                    result[i].max() - result[i].min() + 1e-10
                )

        self._processing_log.append(f"Applied {method} atmospheric correction")
        return result

    def enhance_contrast(
        self,
        data: np.ndarray,
        method: str = "histogram_equalization",
        clip_limit: float = 2.0,
    ) -> np.ndarray:
        """Enhance image contrast.

        Args:
            data: Input array (bands, height, width) or (height, width)
            method: Enhancement method ('histogram_equalization', 'clahe', 'gamma')
            clip_limit: CLAHE clip limit

        Returns:
            Contrast enhanced array
        """
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        result = data.copy().astype(np.float32)

        for i in range(result.shape[0]):
            band = result[i]

            if method == "histogram_equalization":
                band = exposure.equalize_hist(band)
            elif method == "clahe":
                # Normalize to 0-255 for CLAHE
                band_norm = (
                    (band - band.min()) / (band.max() - band.min() + 1e-10) * 255
                ).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
                band = clahe.apply(band_norm).astype(np.float32) / 255.0
            elif method == "gamma":
                band = exposure.adjust_gamma(band, gamma=0.8)

            result[i] = band

        self._processing_log.append(f"Enhanced contrast using {method}")
        return result

    def reduce_noise(
        self, data: np.ndarray, method: str = "gaussian", sigma: float = 1.0
    ) -> np.ndarray:
        """Reduce noise in satellite imagery.

        Args:
            data: Input array (bands, height, width)
            method: Denoising method ('gaussian', 'median', 'bilateral', 'nlmeans')
            sigma: Sigma for Gaussian filter

        Returns:
            Denoised array
        """
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        result = data.copy().astype(np.float32)

        for i in range(result.shape[0]):
            band = result[i]

            if method == "gaussian":
                band = ndimage.gaussian_filter(band, sigma=sigma)
            elif method == "median":
                band = ndimage.median_filter(band, size=3)
            elif method == "bilateral":
                band_norm = (
                    (band - band.min()) / (band.max() - band.min() + 1e-10) * 255
                ).astype(np.uint8)
                band = (
                    cv2.bilateralFilter(
                        band_norm, d=9, sigmaColor=75, sigmaSpace=75
                    ).astype(np.float32)
                    / 255.0
                )
            elif method == "nlmeans":
                band = restoration.denoise_nl_means(band, h=0.1, fast_mode=True)

            result[i] = band

        self._processing_log.append(f"Reduced noise using {method}")
        return result

    def sharpen(
        self, data: np.ndarray, method: str = "unsharp_mask", amount: float = 1.5
    ) -> np.ndarray:
        """Sharpen satellite imagery.

        Args:
            data: Input array (bands, height, width)
            method: Sharpening method ('unsharp_mask', 'laplacian')
            amount: Sharpening amount

        Returns:
            Sharpened array
        """
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        result = data.copy().astype(np.float32)

        for i in range(result.shape[0]):
            band = result[i]

            if method == "unsharp_mask":
                blurred = ndimage.gaussian_filter(band, sigma=1.0)
                band = band + amount * (band - blurred)
            elif method == "laplacian":
                laplacian = filters.laplace(band)
                band = band - amount * laplacian

            result[i] = np.clip(band, 0, 1)

        self._processing_log.append(f"Sharpened using {method}")
        return result

    def cloud_mask(
        self, data: np.ndarray, threshold: float = 0.9, method: str = "threshold"
    ) -> np.ndarray:
        """Create a cloud mask for satellite imagery.

        Args:
            data: Input array (bands, height, width)
            threshold: Threshold for cloud detection
            method: Detection method ('threshold', 'multi_band')

        Returns:
            Binary cloud mask (1 = cloud, 0 = clear)
        """
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        if method == "threshold":
            # Simple threshold-based cloud detection
            # Clouds are typically bright in all bands
            brightness = data.mean(axis=0)
            mask = (brightness > threshold).astype(np.uint8)

        elif method == "multi_band":
            # Multi-band cloud detection
            # Use band ratios and thresholds
            if data.shape[0] >= 4:
                # NDVI-based: clouds have low NDVI
                ndvi = (data[3] - data[2]) / (data[3] + data[2] + 1e-10)
                brightness = data.mean(axis=0)
                mask = ((brightness > 0.7) & (ndvi < 0.1)).astype(np.uint8)
            else:
                mask = (data.mean(axis=0) > threshold).astype(np.uint8)

        self._processing_log.append(f"Created cloud mask using {method}")
        return mask

    def pan_sharpen(
        self, ms_data: np.ndarray, pan_data: np.ndarray, method: str = "brovey"
    ) -> np.ndarray:
        """Pan-sharpen multispectral image using panchromatic band.

        Args:
            ms_data: Multispectral data (bands, height, width)
            pan_data: Panchromatic data (height, width)
            method: Sharpening method ('brovey', 'simple_mean')

        Returns:
            Pan-sharpened multispectral array
        """
        if pan_data.ndim == 2:
            pan_data = pan_data[np.newaxis, :, :]

        # Ensure pan data is same size as ms data
        if pan_data.shape[1:] != ms_data.shape[1:]:
            pan_data = cv2.resize(pan_data[0], (ms_data.shape[2], ms_data.shape[1]))
            pan_data = pan_data[np.newaxis, :, :]

        result = np.zeros_like(ms_data, dtype=np.float32)

        if method == "brovey":
            # Brovey transform
            ms_sum = ms_data.sum(axis=0) + 1e-10
            for i in range(ms_data.shape[0]):
                result[i] = (ms_data[i] / ms_sum) * pan_data[0]
        elif method == "simple_mean":
            ms_mean = ms_data.mean(axis=0)
            ratio = pan_data[0] / (ms_mean + 1e-10)
            result = ms_data * ratio[np.newaxis, :, :]

        self._processing_log.append(f"Pan-sharpened using {method}")
        return result

    def resample(
        self, data: np.ndarray, scale_factor: float, method: str = "bilinear"
    ) -> np.ndarray:
        """Resample image to different resolution.

        Args:
            data: Input array (bands, height, width)
            scale_factor: Scale factor (>1 to upsample, <1 to downsample)
            method: Interpolation method ('bilinear', 'nearest', 'lanczos')

        Returns:
            Resampled array
        """
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        interp_methods = {
            "bilinear": cv2.INTER_LINEAR,
            "nearest": cv2.INTER_NEAREST,
            "lanczos": cv2.INTER_LANCZOS4,
        }

        cv_method = interp_methods.get(method, cv2.INTER_LINEAR)

        new_height = int(data.shape[1] * scale_factor)
        new_width = int(data.shape[2] * scale_factor)
        result = np.zeros((data.shape[0], new_height, new_width), dtype=np.float32)

        for i in range(data.shape[0]):
            band = data[i]
            result[i] = cv2.resize(
                band, (new_width, new_height), interpolation=cv_method
            )

        self._processing_log.append(
            f"Resampled with scale {scale_factor} using {method}"
        )
        return result

    def get_processing_log(self) -> List[str]:
        """Get the processing log."""
        return self._processing_log.copy()

    def clear_log(self):
        """Clear the processing log."""
        self._processing_log = []
