"""
src/udfs/segmentation.py
Pixeltable UDFs for point cloud segmentation.
"""
from __future__ import annotations

import json

import numpy as np
import pixeltable as pxt

from config import settings


@pxt.udf(return_type=pxt.JsonType())
def segment_by_height(
    laz_path: str,
    n_bins: int = 10,
) -> dict:
    """
    Segment the point cloud into equal-height bands and return per-band counts.

    Returns:
        bands: list of {z_min, z_max, count, fraction}
        total_points: int
        z_range_m: float
    """
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    zs = np.concatenate([a["Z"] for a in pipeline.arrays if len(a) > 0])
    if len(zs) == 0:
        return {"error": "empty point cloud"}

    z_min, z_max = float(zs.min()), float(zs.max())
    edges = np.linspace(z_min, z_max, n_bins + 1)
    bands = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (zs >= lo) & (zs < hi) if i < n_bins - 1 else (zs >= lo) & (zs <= hi)
        count = int(mask.sum())
        bands.append(
            {
                "z_min": round(float(lo), 4),
                "z_max": round(float(hi), 4),
                "count": count,
                "fraction": round(count / len(zs), 4),
            }
        )

    return {
        "bands": bands,
        "total_points": int(len(zs)),
        "z_range_m": round(z_max - z_min, 4),
    }


@pxt.udf(return_type=pxt.JsonType())
def segment_by_return(laz_path: str) -> dict:
    """
    Segment points by return number (first / intermediate / last return).

    Returns per-return counts and fractions.
    """
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    segments: dict[str, int] = {"first": 0, "intermediate": 0, "last": 0, "single": 0}
    total = 0

    for arr in pipeline.arrays:
        if "ReturnNumber" not in arr.dtype.names or "NumberOfReturns" not in arr.dtype.names:
            continue
        rn = arr["ReturnNumber"]
        nor = arr["NumberOfReturns"]
        total += len(rn)
        segments["single"] += int(np.sum((nor == 1)))
        segments["first"] += int(np.sum((rn == 1) & (nor > 1)))
        segments["last"] += int(np.sum((rn == nor) & (nor > 1)))
        segments["intermediate"] += int(
            np.sum((rn > 1) & (rn < nor) & (nor > 2))
        )

    if total == 0:
        return {"error": "no return number data"}

    return {
        **{k: {"count": v, "fraction": round(v / total, 4)} for k, v in segments.items()},
        "total_points": total,
    }
