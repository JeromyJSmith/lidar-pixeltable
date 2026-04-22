"""
src/udfs/intensity.py
Pixeltable UDFs for LiDAR intensity analysis.
"""
from __future__ import annotations

import json
from typing import List

import numpy as np
import pixeltable as pxt


@pxt.udf(return_type=pxt.JsonType())
def normalise_intensity(laz_path: str, method: str = "minmax") -> dict:
    """
    Normalise intensity values and return summary statistics.

    *method*: "minmax" (0–1) | "zscore" | "percentile"

    Returns: mean, std, min, max of normalised intensities + output stats.
    """
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    intensities = np.concatenate(
        [a["Intensity"].astype(float) for a in pipeline.arrays if len(a) > 0]
    )

    if len(intensities) == 0:
        return {"error": "no intensity data"}

    if method == "minmax":
        lo, hi = intensities.min(), intensities.max()
        norm = (intensities - lo) / (hi - lo + 1e-9)
    elif method == "zscore":
        norm = (intensities - intensities.mean()) / (intensities.std() + 1e-9)
    elif method == "percentile":
        p2, p98 = np.percentile(intensities, [2, 98])
        norm = np.clip((intensities - p2) / (p98 - p2 + 1e-9), 0, 1)
    else:
        return {"error": f"unknown method: {method}"}

    return {
        "method": method,
        "mean": float(norm.mean()),
        "std": float(norm.std()),
        "min": float(norm.min()),
        "max": float(norm.max()),
        "total_points": int(len(intensities)),
    }


@pxt.udf(return_type=pxt.JsonType())
def intensity_histogram(laz_path: str, bins: int = 64) -> dict:
    """
    Return a histogram of raw intensity values.

    Returns: bin_edges (list[float]), counts (list[int]).
    """
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    intensities = np.concatenate(
        [a["Intensity"].astype(float) for a in pipeline.arrays if len(a) > 0]
    )

    if len(intensities) == 0:
        return {"error": "no intensity data"}

    counts, edges = np.histogram(intensities, bins=bins)
    return {
        "bin_edges": edges.tolist(),
        "counts": counts.tolist(),
        "total_points": int(len(intensities)),
        "bins": bins,
    }
