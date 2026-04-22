"""
src/udfs/geometry.py
Pixeltable UDFs for point cloud geometric analysis.
"""
from __future__ import annotations

import json

import numpy as np
import pixeltable as pxt


@pxt.udf(return_type=pxt.JsonType())
def compute_bbox(laz_path: str) -> dict:
    """
    Compute the 3-D axis-aligned bounding box of a point cloud.

    Returns:
        min_x, min_y, min_z, max_x, max_y, max_z, width_m, depth_m, height_m
    """
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    xs, ys, zs = [], [], []
    for arr in pipeline.arrays:
        xs.extend(arr["X"].tolist())
        ys.extend(arr["Y"].tolist())
        zs.extend(arr["Z"].tolist())

    if not xs:
        return {"error": "empty point cloud"}

    return {
        "min_x": float(min(xs)),
        "min_y": float(min(ys)),
        "min_z": float(min(zs)),
        "max_x": float(max(xs)),
        "max_y": float(max(ys)),
        "max_z": float(max(zs)),
        "width_m": float(max(xs) - min(xs)),
        "depth_m": float(max(ys) - min(ys)),
        "height_m": float(max(zs) - min(zs)),
    }


@pxt.udf(return_type=pxt.JsonType())
def compute_centroid(laz_path: str) -> dict:
    """Return the centroid (mean X/Y/Z) of the point cloud."""
    import pdal

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    all_pts = [
        np.column_stack([a["X"], a["Y"], a["Z"]])
        for a in pipeline.arrays
        if len(a) > 0
    ]
    if not all_pts:
        return {"error": "empty point cloud"}

    pts = np.vstack(all_pts)
    centroid = pts.mean(axis=0)
    return {"x": float(centroid[0]), "y": float(centroid[1]), "z": float(centroid[2])}


@pxt.udf(return_type=pxt.JsonType())
def compute_convex_hull(laz_path: str, dims: str = "xy") -> dict:
    """
    Compute the 2-D (XY) convex hull of the point cloud footprint.

    Returns GeoJSON-style polygon coordinates and area (m²).
    *dims* — currently only 'xy' is supported.
    """
    import pdal
    from scipy.spatial import ConvexHull

    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    pts_list = [
        np.column_stack([a["X"], a["Y"]])
        for a in pipeline.arrays
        if len(a) >= 3
    ]
    if not pts_list:
        return {"error": "not enough points"}

    pts = np.vstack(pts_list)
    hull = ConvexHull(pts)
    vertices = pts[hull.vertices].tolist()
    # close ring
    vertices.append(vertices[0])

    return {
        "type": "Polygon",
        "coordinates": [vertices],
        "area_m2": float(hull.volume),   # in 2-D, hull.volume == area
        "perimeter_m": float(hull.area),  # in 2-D, hull.area == perimeter
        "vertex_count": int(len(hull.vertices)),
    }
