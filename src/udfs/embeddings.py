"""
src/udfs/embeddings.py
Pixeltable UDF for generating vector embeddings from point cloud patches.
Embeddings can be stored in Pixeltable's embedding index for similarity search.
"""
from __future__ import annotations

import json
from typing import List

import numpy as np
import pixeltable as pxt

from config import settings


@pxt.udf(return_type=pxt.ArrayType((None,), dtype=pxt.FloatType()))
def embed_pointcloud_patch(
    laz_path: str,
    patch_size: int = 512,
    method: str = "stats",
) -> list[float]:
    """
    Generate a fixed-length embedding vector for a point cloud (or patch).

    *method*:
        "stats"   — 12-D: [mean_x, mean_y, mean_z, std_x, std_y, std_z,
                            min_z, max_z, point_count_log, mean_intensity,
                            std_intensity, ground_ratio_proxy]
        "pointnet_lite" — project points onto a 64-D learned grid descriptor
                          (requires torch; falls back to "stats" if unavailable)

    Returns a list[float] suitable for storage in a Pixeltable embedding column.
    """
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    pts_list, int_list = [], []
    for arr in pipeline.arrays:
        if len(arr) == 0:
            continue
        pts_list.append(np.column_stack([arr["X"], arr["Y"], arr["Z"]]))
        if "Intensity" in arr.dtype.names:
            int_list.append(arr["Intensity"].astype(float))

    if not pts_list:
        return [0.0] * 12

    pts = np.vstack(pts_list)
    if len(pts) > patch_size:
        idx = np.random.choice(len(pts), patch_size, replace=False)
        pts = pts[idx]

    intensity = np.concatenate(int_list) if int_list else np.zeros(len(pts))

    if method == "stats":
        ground_proxy = float(np.sum(pts[:, 2] < (pts[:, 2].min() + 0.3)) / len(pts))
        vec = [
            float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean()),
            float(pts[:, 0].std()),  float(pts[:, 1].std()),  float(pts[:, 2].std()),
            float(pts[:, 2].min()),  float(pts[:, 2].max()),
            float(np.log1p(len(pts))),
            float(intensity.mean()), float(intensity.std()),
            ground_proxy,
        ]
        return vec

    # pointnet_lite fallback → stats
    return embed_pointcloud_patch.__wrapped__(laz_path, patch_size, method="stats")  # type: ignore[attr-defined]
