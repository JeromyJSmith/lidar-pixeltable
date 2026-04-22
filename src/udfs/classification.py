"""
src/udfs/classification.py
Pixeltable UDFs for LiDAR point classification using PDAL pipelines.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pixeltable as pxt

from config import settings


# ── Ground Classification (PDAL SMRF) ────────────────────────────────────────

@pxt.udf(return_type=pxt.JsonType())
def classify_ground(
    laz_path: str,
    slope: float = 0.15,
    window: float = 18.0,
    threshold: float = 0.5,
    scalar: float = 1.25,
) -> dict:
    """
    Classify ground points in a LAZ/LAS file using the PDAL SMRF filter.

    Returns a dict with:
        - output_path: str  — path to classified LAZ
        - ground_count: int
        - total_count: int
        - ground_ratio: float
    """
    import pdal

    output_path = str(
        settings.pointcloud_dir / (Path(laz_path).stem + "_ground.laz")
    )

    pipeline_json = json.dumps(
        {
            "pipeline": [
                laz_path,
                {
                    "type": "filters.smrf",
                    "slope": slope,
                    "window": window,
                    "threshold": threshold,
                    "scalar": scalar,
                },
                {
                    "type": "filters.range",
                    "limits": f"Classification[{settings.ground_classification_class}:{settings.ground_classification_class}]",
                },
                {"type": "writers.las", "filename": output_path, "compression": "true"},
            ]
        }
    )

    pipeline = pdal.Pipeline(pipeline_json)
    pipeline.execute()

    arrays = pipeline.arrays
    total = sum(len(a) for a in arrays) if arrays else 0
    ground = sum(
        int(np.sum(a["Classification"] == settings.ground_classification_class))
        for a in arrays
        if "Classification" in a.dtype.names
    )

    return {
        "output_path": output_path,
        "ground_count": ground,
        "total_count": total,
        "ground_ratio": round(ground / total, 4) if total > 0 else 0.0,
    }


# ── Vegetation Classification (PDAL HAG + height thresholds) ─────────────────

@pxt.udf(return_type=pxt.JsonType())
def classify_vegetation(
    laz_path: str,
    low_max: float = 0.5,
    medium_max: float = 2.0,
    high_min: float = 2.0,
) -> dict:
    """
    Classify vegetation into low / medium / high canopy strata using
    PDAL height-above-ground (HAG) filter.

    Returns a dict with per-strata point counts and the output path.
    """
    import pdal

    stem = Path(laz_path).stem
    output_path = str(settings.pointcloud_dir / f"{stem}_vegetation.laz")

    pipeline_json = json.dumps(
        {
            "pipeline": [
                laz_path,
                {"type": "filters.hag_nn"},
                {"type": "writers.las", "filename": output_path, "compression": "true"},
            ]
        }
    )

    pipeline = pdal.Pipeline(pipeline_json)
    pipeline.execute()

    strata: dict[str, int] = {"low": 0, "medium": 0, "high": 0}
    for arr in pipeline.arrays:
        if "HeightAboveGround" not in arr.dtype.names:
            continue
        hag = arr["HeightAboveGround"]
        strata["low"] += int(np.sum((hag > 0) & (hag <= low_max)))
        strata["medium"] += int(np.sum((hag > low_max) & (hag <= medium_max)))
        strata["high"] += int(np.sum(hag > high_min))

    return {"output_path": output_path, **strata}
