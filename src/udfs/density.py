"""
src/udfs/density.py
Pixeltable UDFs for point cloud density analysis.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pixeltable as pxt

from config import settings


@pxt.udf(return_type=pxt.JsonType())
def compute_point_density(laz_path: str, radius: float = 1.0) -> dict:
    """
    Compute per-point neighbourhood density (points within *radius* metres).

    Returns:
        mean_density, median_density, std_density, min_density, max_density
    """
    import pdal

    pipeline_json = json.dumps({"pipeline": [laz_path]})
    pipeline = pdal.Pipeline(pipeline_json)
    pipeline.execute()

    results: list[dict] = []
    for arr in pipeline.arrays:
        if len(arr) == 0:
            continue
        pts = np.column_stack([arr["X"], arr["Y"], arr["Z"]])
        from scipy.spatial import KDTree
        tree = KDTree(pts)
        counts = tree.query_ball_point(pts, r=radius, return_length=True)
        # subtract self
        counts = np.asarray(counts, dtype=float) - 1
        results.append(
            {
                "mean_density": float(counts.mean()),
                "median_density": float(np.median(counts)),
                "std_density": float(counts.std()),
                "min_density": float(counts.min()),
                "max_density": float(counts.max()),
                "total_points": int(len(pts)),
            }
        )

    if not results:
        return {"error": "no points loaded"}

    # aggregate across tiles
    total = sum(r["total_points"] for r in results)
    weighted_mean = sum(r["mean_density"] * r["total_points"] for r in results) / total
    return {
        "mean_density": round(weighted_mean, 4),
        "median_density": round(float(np.median([r["median_density"] for r in results])), 4),
        "min_density": min(r["min_density"] for r in results),
        "max_density": max(r["max_density"] for r in results),
        "total_points": total,
        "radius_m": radius,
    }


@pxt.udf(return_type=pxt.JsonType())
def compute_voxel_density(
    laz_path: str,
    voxel_size: float | None = None,
) -> dict:
    """
    Downsample to a voxel grid and return voxel occupancy statistics.

    *voxel_size* defaults to ``settings.voxel_size``.
    """
    import pdal

    vs = voxel_size if voxel_size is not None else settings.voxel_size

    pipeline_json = json.dumps(
        {
            "pipeline": [
                laz_path,
                {"type": "filters.voxelgrid", "leaf_x": vs, "leaf_y": vs, "leaf_z": vs},
            ]
        }
    )
    pipeline = pdal.Pipeline(pipeline_json)
    pipeline.execute()

    original_pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    original_pipeline.execute()

    original_count = sum(len(a) for a in original_pipeline.arrays)
    voxel_count = sum(len(a) for a in pipeline.arrays)
    reduction = 1.0 - (voxel_count / original_count) if original_count > 0 else 0.0

    return {
        "voxel_size_m": vs,
        "original_points": original_count,
        "voxel_points": voxel_count,
        "reduction_ratio": round(reduction, 4),
    }
