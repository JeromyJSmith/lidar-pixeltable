"""
src/udfs/normals.py
Pixeltable UDF for surface normal estimation using Open3D.
"""
from __future__ import annotations

import json

import pixeltable as pxt


@pxt.udf(return_type=pxt.JsonType())
def estimate_normals(
    laz_path: str,
    radius: float = 0.5,
    max_nn: int = 30,
    orient_camera: bool = True,
) -> dict:
    """
    Estimate point normals using Open3D hybrid search.

    Parameters:
        radius      — search radius in metres
        max_nn      — maximum nearest neighbours
        orient_camera — orient normals toward the (0, 0, 1000) virtual camera

    Returns:
        output_path: path to PLY with normals
        mean_curvature: average estimated curvature
        total_points: int
    """
    import numpy as np
    import open3d as o3d
    import pdal
    from pathlib import Path
    from config import settings

    # --- load via PDAL ---
    pipeline = pdal.Pipeline(json.dumps({"pipeline": [laz_path]}))
    pipeline.execute()

    pts_list = [
        np.column_stack([a["X"], a["Y"], a["Z"]])
        for a in pipeline.arrays
        if len(a) > 0
    ]
    if not pts_list:
        return {"error": "empty point cloud"}

    pts = np.vstack(pts_list)

    # --- Open3D normal estimation ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    if orient_camera:
        pcd.orient_normals_towards_camera_location(camera_location=[0.0, 0.0, 1000.0])

    output_path = str(
        settings.pointcloud_dir / (Path(laz_path).stem + "_normals.ply")
    )
    o3d.io.write_point_cloud(output_path, pcd)

    normals_arr = np.asarray(pcd.normals)
    # curvature proxy: norm deviation from unit vector
    curvature = float(np.abs(np.linalg.norm(normals_arr, axis=1) - 1.0).mean())

    return {
        "output_path": output_path,
        "mean_curvature": round(curvature, 6),
        "total_points": int(len(pts)),
        "radius_m": radius,
        "max_nn": max_nn,
    }
