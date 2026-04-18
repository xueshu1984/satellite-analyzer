"""
Visualization Module

Interactive and static visualization for satellite imagery:
- RGB composites and false color composites
- Spectral index maps
- Classification overlays
- Interactive maps with folium/leafmap
- Statistical charts
- Export capabilities
"""

import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Union
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle, Polygon
import folium
from folium import plugins
import cv2


class Visualizer:
    """Visualize satellite imagery and analysis results."""

    # Color maps for different visualizations
    COLORMAPS = {
        "ndvi": "RdYlGn",
        "ndwi": "Blues",
        "ndbi": "Reds",
        "elevation": "terrain",
        "temperature": "hot",
        "classification": "tab20",
        "segmentation": "nipy_spectral",
    }

    def __init__(self, output_dir: str = "./output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def display_rgb(
        self,
        data: np.ndarray,
        bands: Tuple[int, int, int] = (2, 1, 0),
        stretch: bool = True,
        percentile: float = 2.0,
        title: str = "RGB Composite",
        save: bool = False,
        filename: str = "rgb.png",
    ) -> plt.Figure:
        """Display RGB composite of satellite imagery.

        Args:
            data: Input array (bands, height, width)
            bands: Band indices for R, G, B channels
            stretch: Apply percentile stretch
            percentile: Percentile for stretching
            title: Plot title
            save: Save to file
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        # Extract RGB bands
        rgb = data[list(bands), :, :].transpose(1, 2, 0).astype(np.float32)

        if stretch:
            for i in range(3):
                p_low = np.percentile(rgb[:, :, i], percentile)
                p_high = np.percentile(rgb[:, :, i], 100 - percentile)
                rgb[:, :, i] = np.clip(
                    (rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1
                )

        ax.imshow(np.clip(rgb, 0, 1))
        ax.set_title(title)
        ax.axis("off")

        if save:
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight")

        return fig

    def display_false_color(
        self,
        data: np.ndarray,
        bands: Tuple[int, int, int] = (3, 2, 1),
        band_labels: Tuple[str, str, str] = ("NIR", "Red", "Green"),
        title: str = "False Color Composite",
        save: bool = False,
        filename: str = "false_color.png",
    ) -> plt.Figure:
        """Display false color composite.

        Args:
            data: Input array (bands, height, width)
            bands: Band indices for R, G, B
            band_labels: Labels for the bands used
            title: Plot title
            save: Save to file
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))

        # False color
        fc = data[list(bands), :, :].transpose(1, 2, 0).astype(np.float32)
        for i in range(3):
            p_low = np.percentile(fc[:, :, i], 2)
            p_high = np.percentile(fc[:, :, i], 98)
            fc[:, :, i] = np.clip(
                (fc[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1
            )

        axes[0].imshow(np.clip(fc, 0, 1))
        axes[0].set_title(
            f"False Color ({band_labels[0]}-{band_labels[1]}-{band_labels[2]})"
        )
        axes[0].axis("off")

        # Histogram
        for i, label in enumerate(band_labels):
            axes[1].hist(fc[:, :, i].flatten(), bins=100, alpha=0.5, label=label)
        axes[1].set_xlabel("Pixel Value")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Band Histogram")
        axes[1].legend()

        if save:
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight")

        return fig

    def display_index_map(
        self,
        index_data: np.ndarray,
        index_name: str = "ndvi",
        title: Optional[str] = None,
        colormap: Optional[str] = None,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> plt.Figure:
        """Display a spectral index map.

        Args:
            index_data: Computed index array
            index_name: Name of the index
            title: Plot title
            colormap: Matplotlib colormap name
            save: Save to file
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 0.05]}
        )

        if colormap is None:
            colormap = self.COLORMAPS.get(index_name, "viridis")

        if title is None:
            title = f"{index_name.upper()} Map"

        vmin, vmax = -1, 1
        if index_name in ["ndwi", "ndbi"]:
            vmin, vmax = -1, 1

        im = ax1.imshow(index_data, cmap=colormap, vmin=vmin, vmax=vmax)
        ax1.set_title(title)
        ax1.axis("off")

        plt.colorbar(im, cax=ax2, label=index_name.upper())

        if save:
            filepath = self.output_dir / (filename or f"{index_name}.png")
            fig.savefig(filepath, dpi=150, bbox_inches="tight")

        return fig

    def display_classification(
        self,
        labels: np.ndarray,
        class_map: Dict[int, str],
        title: str = "Land Cover Classification",
        save: bool = False,
        filename: str = "classification.png",
    ) -> plt.Figure:
        """Display classification result.

        Args:
            labels: Label array
            class_map: Mapping of label to class name
            title: Plot title
            save: Save to file
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        n_classes = len(class_map)
        cmap = plt.cm.get_cmap("tab20", n_classes)

        im = ax.imshow(labels, cmap=cmap, vmin=0, vmax=n_classes - 1)
        ax.set_title(title)
        ax.axis("off")

        # Create legend
        legend_elements = [
            plt.Rectangle(
                (0, 0),
                1,
                1,
                facecolor=cmap(i / n_classes),
                label=class_map.get(i, f"Class {i}"),
            )
            for i in range(n_classes)
        ]
        ax.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(1.15, 1))

        if save:
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight")

        return fig

    def display_bands(
        self,
        data: np.ndarray,
        band_names: Optional[List[str]] = None,
        max_bands: int = 9,
        save: bool = False,
        filename: str = "bands.png",
    ) -> plt.Figure:
        """Display individual bands.

        Args:
            data: Input array (bands, height, width)
            band_names: Names for each band
            max_bands: Maximum bands to display
            save: Save to file
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        n_bands = min(data.shape[0], max_bands)
        cols = min(3, n_bands)
        rows = (n_bands + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
        if n_bands == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for i in range(n_bands):
            band = data[i]
            p_low, p_high = np.percentile(band, 2), np.percentile(band, 98)
            band_display = np.clip((band - p_low) / (p_high - p_low + 1e-10), 0, 1)

            name = band_names[i] if band_names else f"Band {i + 1}"
            axes[i].imshow(band_display, cmap="gray")
            axes[i].set_title(f"{name}\nMean: {band.mean():.3f}, Std: {band.std():.3f}")
            axes[i].axis("off")

        for i in range(n_bands, len(axes)):
            axes[i].axis("off")

        plt.tight_layout()

        if save:
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight")

        return fig

    def create_interactive_map(
        self,
        data: np.ndarray,
        center: Tuple[float, float] = None,
        zoom: int = 12,
        title: str = "Satellite View",
        overlay_data: Optional[np.ndarray] = None,
        overlay_opacity: float = 0.6,
        save: bool = False,
        filename: str = "map.html",
    ) -> folium.Map:
        """Create an interactive map with folium.

        Args:
            data: Satellite image array (bands, height, width) or numpy array
            center: Map center (lat, lon)
            zoom: Initial zoom level
            title: Map title
            overlay_data: Optional overlay data (e.g., classification mask)
            overlay_opacity: Opacity of overlay
            save: Save to file
            filename: Output filename

        Returns:
            Folium map object
        """
        if center is None:
            center = (39.9042, 116.4074)  # Default: Beijing

        # Create RGB image for display
        if data.ndim == 3 and data.shape[0] >= 3:
            rgb = data[[2, 1, 0], :, :].transpose(1, 2, 0).astype(np.float32)
            for i in range(3):
                p_low, p_high = (
                    np.percentile(rgb[:, :, i], 2),
                    np.percentile(rgb[:, :, i], 98),
                )
                rgb[:, :, i] = np.clip(
                    (rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1
                )
            rgb = (rgb * 255).astype(np.uint8)
        else:
            rgb = (data * 255).astype(np.uint8)
            if rgb.ndim == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)

        # Create map
        m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")

        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Esri Satellite",
            overlay=False,
        ).add_to(m)

        # Add image overlay if data is not too large
        height, width = rgb.shape[:2]
        if height * width < 1000000:  # Only for images < 1MP
            import base64
            from io import BytesIO

            buffered = BytesIO()
            plt.imsave(buffered, rgb, format="png")
            img_str = base64.b64encode(buffered.getvalue()).decode()

            folium.raster_layers.ImageOverlay(
                image=f"data:image/png;base64,{img_str}",
                bounds=[
                    [center[0] - 0.01, center[1] - 0.01],
                    [center[0] + 0.01, center[1] + 0.01],
                ],
                opacity=0.8,
                name="Satellite Image",
            ).add_to(m)

        # Add overlay if provided
        if overlay_data is not None:
            overlay_colored = np.zeros(
                (overlay_data.shape[0], overlay_data.shape[1], 4), dtype=np.uint8
            )
            unique_vals = np.unique(overlay_data)
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_vals)))

            for i, val in enumerate(unique_vals):
                mask = overlay_data == val
                overlay_colored[mask, :3] = (colors[i, :3] * 255).astype(np.uint8)
                overlay_colored[mask, 3] = int(overlay_opacity * 255)

            import base64
            from io import BytesIO

            buffered = BytesIO()
            plt.imsave(buffered, overlay_colored, format="png")
            img_str = base64.b64encode(buffered.getvalue()).decode()

            folium.raster_layers.ImageOverlay(
                image=f"data:image/png;base64,{img_str}",
                bounds=[
                    [center[0] - 0.01, center[1] - 0.01],
                    [center[0] + 0.01, center[1] + 0.01],
                ],
                opacity=overlay_opacity,
                name="Analysis Overlay",
            ).add_to(m)

        folium.LayerControl().add_to(m)

        if save:
            filepath = self.output_dir / filename
            m.save(str(filepath))

        return m

    def create_dashboard(
        self,
        data: np.ndarray,
        results: Dict[str, Any],
        save: bool = False,
        filename: str = "dashboard.png",
    ) -> plt.Figure:
        """Create a comprehensive analysis dashboard.

        Args:
            data: Input satellite data (bands, height, width)
            results: Analysis results dictionary
            save: Save to file
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 15))

        # Create grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # RGB composite
        ax1 = fig.add_subplot(gs[0, 0])
        rgb = data[[2, 1, 0], :, :].transpose(1, 2, 0).astype(np.float32)
        for i in range(3):
            p_low, p_high = (
                np.percentile(rgb[:, :, i], 2),
                np.percentile(rgb[:, :, i], 98),
            )
            rgb[:, :, i] = np.clip(
                (rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10), 0, 1
            )
        ax1.imshow(np.clip(rgb, 0, 1))
        ax1.set_title("RGB Composite")
        ax1.axis("off")

        # NDVI
        if "vegetation" in results and "ndvi" in results["vegetation"]:
            ax2 = fig.add_subplot(gs[0, 1])
            ndvi = results["vegetation"]["ndvi"]
            im2 = ax2.imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)
            ax2.set_title("NDVI")
            ax2.axis("off")
            plt.colorbar(im2, ax=ax2, shrink=0.8)

        # NDWI
        if "water" in results and "water_mask" in results["water"]:
            ax3 = fig.add_subplot(gs[0, 2])
            ax3.imshow(results["water"]["water_mask"], cmap="Blues")
            ax3.set_title("Water Detection")
            ax3.axis("off")

        # Classification
        if "land_cover" in results and "labels" in results["land_cover"]:
            ax4 = fig.add_subplot(gs[1, 0])
            labels = results["land_cover"]["labels"]
            cmap = plt.cm.get_cmap(
                "tab20", len(results["land_cover"].get("class_map", {}))
            )
            ax4.imshow(labels, cmap=cmap)
            ax4.set_title("Land Cover Classification")
            ax4.axis("off")

        # Vegetation statistics
        if "vegetation" in results and "statistics" in results["vegetation"]:
            ax5 = fig.add_subplot(gs[1, 1])
            stats = results["vegetation"]["statistics"]
            classes = list(stats.keys())
            percentages = [stats[c]["percentage"] for c in classes]
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(classes)))
            ax5.barh(classes, percentages, color=colors)
            ax5.set_xlabel("Percentage (%)")
            ax5.set_title("Vegetation Distribution")

        # Building detection
        if "buildings" in results:
            ax6 = fig.add_subplot(gs[1, 2])
            if "mask" in results["buildings"]:
                ax6.imshow(results["buildings"]["mask"], cmap="Reds")
                ax6.set_title(f"Buildings Detected: {results['buildings']['count']}")
                ax6.axis("off")

        # Band histograms
        ax7 = fig.add_subplot(gs[2, :])
        for i in range(min(data.shape[0], 4)):
            band = data[i]
            ax7.hist(band.flatten(), bins=100, alpha=0.5, label=f"Band {i + 1}")
        ax7.set_xlabel("Pixel Value")
        ax7.set_ylabel("Frequency")
        ax7.set_title("Band Histograms")
        ax7.legend()

        fig.suptitle(
            "Satellite Image Analysis Dashboard", fontsize=16, fontweight="bold"
        )

        if save:
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=150, bbox_inches="tight")

        return fig

    def export_results_summary(
        self, results: Dict[str, Any], output_file: str = "analysis_summary.txt"
    ) -> str:
        """Export a text summary of analysis results.

        Args:
            results: Analysis results dictionary
            output_file: Output filename

        Returns:
            Path to saved file
        """
        filepath = self.output_dir / output_file

        with open(filepath, "w") as f:
            f.write("=" * 60 + "\n")
            f.write("SATELLITE IMAGE ANALYSIS SUMMARY\n")
            f.write("=" * 60 + "\n\n")

            for category, data in results.items():
                f.write(f"\n--- {category.upper()} ---\n")
                if isinstance(data, dict):
                    for key, value in data.items():
                        if key not in [
                            "mask",
                            "labels",
                            "segments",
                            "contour",
                            "ndvi",
                            "classification",
                            "diff",
                        ]:
                            f.write(f"  {key}: {value}\n")

            f.write("\n" + "=" * 60 + "\n")

        return str(filepath)
