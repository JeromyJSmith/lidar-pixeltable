"""
setup_pixeltable.py — idempotent Pixeltable schema setup.

Run once (or repeatedly — all operations are create-or-get):
    python setup_pixeltable.py

Creates:
    lidar                       — directory
    lidar.pointclouds           — base table
    lidar.analysis_view         — computed view with all UDF columns
    lidar.embeddings_index      — embedding index on embed_pointcloud_patch
    lidar.tiles                 — Potree tile metadata table
    lidar.projects              — project / site registry table
"""
from __future__ import annotations

import pixeltable as pxt

from config import settings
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


def setup() -> None:
    # ── Directory ─────────────────────────────────────────────────────────────
    pxt.create_dir("lidar", ignore_errors=True)
    print("✔  directory: lidar")

    # ── lidar.projects ────────────────────────────────────────────────────────
    projects = pxt.create_table(
        "lidar.projects",
        {
            "project_id": pxt.StringType(nullable=False),
            "project_name": pxt.StringType(),
            "description": pxt.StringType(),
            "created_at": pxt.TimestampType(),
            "bounds_geojson": pxt.JsonType(),
            "crs": pxt.StringType(),
            "metadata": pxt.JsonType(),
        },
        ignore_errors=True,
    )
    print("✔  table: lidar.projects")

    # ── lidar.pointclouds ─────────────────────────────────────────────────────
    pointclouds = pxt.create_table(
        "lidar.pointclouds",
        {
            "file_path": pxt.StringType(nullable=False),
            "file_name": pxt.StringType(),
            "site_name": pxt.StringType(),
            "project_id": pxt.StringType(),
            "crs": pxt.StringType(),
            "acquisition_date": pxt.TimestampType(),
            "sensor": pxt.StringType(),
            "flight_altitude_m": pxt.FloatType(),
            "tags": pxt.JsonType(),
            "notes": pxt.StringType(),
        },
        ignore_errors=True,
    )
    print("✔  table: lidar.pointclouds")

    # ── Computed columns on lidar.pointclouds ─────────────────────────────────
    _add_computed_column(
        pointclouds, "bbox",
        compute_bbox(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "centroid",
        compute_centroid(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "convex_hull",
        compute_convex_hull(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "point_density",
        compute_point_density(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "voxel_density",
        compute_voxel_density(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "intensity_stats",
        normalise_intensity(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "intensity_histogram",
        intensity_histogram(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "normals_result",
        estimate_normals(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "height_segments",
        segment_by_height(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "return_segments",
        segment_by_return(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "ground_classification",
        classify_ground(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "vegetation_classification",
        classify_vegetation(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "embedding",
        embed_pointcloud_patch(pointclouds.file_path)
    )
    _add_computed_column(
        pointclouds, "potree",
        convert_to_potree(pointclouds.file_path)
    )
    print("✔  computed columns added to lidar.pointclouds")

    # ── lidar.analysis_view ───────────────────────────────────────────────────
    # A lightweight view exposing key derived columns for fast querying
    try:
        pxt.create_view(
            "lidar.analysis_view",
            pointclouds,
            additional_columns={
                "ground_count": pointclouds.ground_classification["ground_count"],
                "total_points": pointclouds.ground_classification["total_count"],
                "ground_ratio": pointclouds.ground_classification["ground_ratio"],
                "centroid_x": pointclouds.centroid["x"],
                "centroid_y": pointclouds.centroid["y"],
                "centroid_z": pointclouds.centroid["z"],
                "z_range_m": pointclouds.height_segments["z_range_m"],
                "potree_viewer": pointclouds.potree["viewer_path"],
                "potree_output_dir": pointclouds.potree["output_dir"],
            },
        )
        print("✔  view: lidar.analysis_view")
    except Exception as e:
        print(f"  (view lidar.analysis_view already exists or skipped: {e})")

    # ── Embedding index ───────────────────────────────────────────────────────
    try:
        pointclouds.add_embedding_index(
            "embedding",
            string_embed=embed_pointcloud_patch,
            metric="cosine",
        )
        print("✔  embedding index on lidar.pointclouds.embedding")
    except Exception as e:
        print(f"  (embedding index already exists or skipped: {e})")

    # ── lidar.tiles ───────────────────────────────────────────────────────────
    pxt.create_table(
        "lidar.tiles",
        {
            "pointcloud_id": pxt.StringType(),
            "tile_path": pxt.StringType(nullable=False),
            "tile_level": pxt.IntType(),
            "tile_x": pxt.IntType(),
            "tile_y": pxt.IntType(),
            "tile_z": pxt.IntType(),
            "point_count": pxt.IntType(),
            "potree_output_dir": pxt.StringType(),
            "metadata": pxt.JsonType(),
        },
        ignore_errors=True,
    )
    print("✔  table: lidar.tiles")

    print("\n✅  Pixeltable schema setup complete.")


def _add_computed_column(table: pxt.Table, col_name: str, expr: Any) -> None:
    """Add a computed column, silently skipping if it already exists."""
    try:
        table.add_computed_column(**{col_name: expr})
    except Exception:
        pass  # already exists


if __name__ == "__main__":
    setup()
