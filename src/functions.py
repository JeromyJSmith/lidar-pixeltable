"""
src/functions.py
High-level helper functions that compose Pixeltable UDFs and Pixeltable
table operations into pipeline-friendly callables.

These are NOT Pixeltable UDFs themselves — they are Python functions that
orchestrate UDF columns, views, and inserts through the Pixeltable API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pixeltable as pxt

# Re-export all UDFs so callers can do `from src.functions import classify_ground`
from src.udfs import (
    classify_ground,
    classify_vegetation,
    compute_bbox,
    compute_centroid,
    compute_convex_hull,
    compute_point_density,
    compute_voxel_density,
    convert_to_potree,
    embed_pointcloud_patch,
    estimate_normals,
    intensity_histogram,
    normalise_intensity,
    segment_by_height,
    segment_by_return,
)

__all__ = [
    "classify_ground",
    "classify_vegetation",
    "compute_bbox",
    "compute_centroid",
    "compute_convex_hull",
    "compute_point_density",
    "compute_voxel_density",
    "convert_to_potree",
    "embed_pointcloud_patch",
    "estimate_normals",
    "intensity_histogram",
    "normalise_intensity",
    "segment_by_height",
    "segment_by_return",
    # pipeline helpers
    "ingest_pointcloud",
    "run_full_analysis",
    "get_table",
]


# ── Table accessors ──────────────────────────────────────────────────────────

def get_table(name: str) -> pxt.Table:
    """
    Return a Pixeltable table by dotted name (e.g. 'lidar.pointclouds').
    Raises RuntimeError if not found.
    """
    try:
        return pxt.get_table(name)
    except Exception as exc:
        raise RuntimeError(
            f"Table '{name}' not found. Run setup_pixeltable.py first."
        ) from exc


# ── Ingestion helper ─────────────────────────────────────────────────────────

def ingest_pointcloud(
    laz_path: str | Path,
    site_name: str = "",
    project_id: str = "",
    crs: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Insert a LAZ/LAS file row into the Pixeltable ``lidar.pointclouds`` table.

    Pixeltable compute columns will automatically derive UDF outputs (bbox,
    centroid, density, etc.) on first access.

    Returns the inserted row dict.
    """
    from config import settings

    laz_path = Path(laz_path).resolve()
    if not laz_path.exists():
        raise FileNotFoundError(f"LAZ file not found: {laz_path}")

    tbl = get_table("lidar.pointclouds")
    row: dict[str, Any] = {
        "file_path": str(laz_path),
        "file_name": laz_path.name,
        "site_name": site_name or laz_path.stem,
        "project_id": project_id,
        "crs": crs or settings.default_crs,
    }
    if extra_meta:
        row.update(extra_meta)

    tbl.insert([row])
    return row


# ── Full-analysis pipeline ────────────────────────────────────────────────────

def run_full_analysis(laz_path: str | Path) -> dict[str, Any]:
    """
    Run all UDFs synchronously against a single LAZ file and return a
    consolidated result dict.  Useful for ad-hoc / scripted analysis
    outside of Pixeltable's compute-column lazy evaluation.
    """
    p = str(Path(laz_path).resolve())

    return {
        "bbox": compute_bbox(p),
        "centroid": compute_centroid(p),
        "convex_hull": compute_convex_hull(p),
        "point_density": compute_point_density(p),
        "voxel_density": compute_voxel_density(p),
        "intensity_histogram": intensity_histogram(p),
        "normalised_intensity": normalise_intensity(p),
        "normals": estimate_normals(p),
        "height_segments": segment_by_height(p),
        "return_segments": segment_by_return(p),
        "ground_classification": classify_ground(p),
        "vegetation_classification": classify_vegetation(p),
        "embedding": embed_pointcloud_patch(p),
        "potree": convert_to_potree(p),
    }
