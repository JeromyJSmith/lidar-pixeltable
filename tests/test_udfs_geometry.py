"""
tests/test_udfs_geometry.py — Geometry UDF tests.
"""
import pytest
from src.udfs.geometry import compute_bbox, compute_centroid, compute_convex_hull


def test_compute_bbox_keys(sample_laz_path):
    result = compute_bbox(sample_laz_path)
    assert "error" not in result
    for key in ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z",
                "width_m", "depth_m", "height_m"):
        assert key in result, f"Missing key: {key}"


def test_compute_bbox_positive_dimensions(sample_laz_path):
    result = compute_bbox(sample_laz_path)
    assert result["width_m"] > 0
    assert result["depth_m"] > 0
    assert result["height_m"] >= 0


def test_compute_centroid_keys(sample_laz_path):
    result = compute_centroid(sample_laz_path)
    assert "error" not in result
    assert all(k in result for k in ("x", "y", "z"))


def test_compute_centroid_within_bbox(sample_laz_path):
    bbox = compute_bbox(sample_laz_path)
    centroid = compute_centroid(sample_laz_path)
    assert bbox["min_x"] <= centroid["x"] <= bbox["max_x"]
    assert bbox["min_y"] <= centroid["y"] <= bbox["max_y"]
    assert bbox["min_z"] <= centroid["z"] <= bbox["max_z"]


def test_compute_convex_hull_geojson(sample_laz_path):
    result = compute_convex_hull(sample_laz_path)
    assert "error" not in result
    assert result["type"] == "Polygon"
    assert isinstance(result["coordinates"], list)
    assert result["area_m2"] > 0
    assert result["vertex_count"] >= 3
