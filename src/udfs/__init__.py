"""
src/udfs/__init__.py — Pixeltable UDF registry.

All UDFs are registered here so that setup_pixeltable.py and
functions.py can import from a single location.
"""
from .classification import classify_ground, classify_vegetation
from .density import compute_point_density, compute_voxel_density
from .embeddings import embed_pointcloud_patch
from .geometry import compute_bbox, compute_centroid, compute_convex_hull
from .intensity import normalise_intensity, intensity_histogram
from .normals import estimate_normals
from .potree import convert_to_potree
from .segmentation import segment_by_height, segment_by_return

__all__ = [
    # classification
    "classify_ground",
    "classify_vegetation",
    # density
    "compute_point_density",
    "compute_voxel_density",
    # embeddings
    "embed_pointcloud_patch",
    # geometry
    "compute_bbox",
    "compute_centroid",
    "compute_convex_hull",
    # intensity
    "normalise_intensity",
    "intensity_histogram",
    # normals
    "estimate_normals",
    # potree
    "convert_to_potree",
    # segmentation
    "segment_by_height",
    "segment_by_return",
]
