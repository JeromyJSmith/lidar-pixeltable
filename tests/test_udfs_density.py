"""
tests/test_udfs_density.py — Density UDF tests.
"""
import pytest
from src.udfs.density import compute_point_density, compute_voxel_density


def test_point_density_keys(dense_laz_path):
    result = compute_point_density(dense_laz_path, radius=1.0)
    assert "error" not in result
    for key in ("mean_density", "median_density", "min_density", "max_density",
                "total_points", "radius_m"):
        assert key in result, f"Missing key: {key}"


def test_point_density_nonnegative(dense_laz_path):
    result = compute_point_density(dense_laz_path, radius=1.0)
    assert result["mean_density"] >= 0
    assert result["min_density"] >= 0
    assert result["total_points"] > 0


def test_point_density_radius_parameter(dense_laz_path):
    r1 = compute_point_density(dense_laz_path, radius=0.5)
    r2 = compute_point_density(dense_laz_path, radius=2.0)
    # Larger radius should yield higher or equal density
    assert r2["mean_density"] >= r1["mean_density"]


def test_voxel_density_keys(sample_laz_path):
    result = compute_voxel_density(sample_laz_path, voxel_size=0.5)
    assert "error" not in result
    for key in ("voxel_size_m", "original_points", "voxel_points", "reduction_ratio"):
        assert key in result


def test_voxel_density_reduction(sample_laz_path):
    result = compute_voxel_density(sample_laz_path, voxel_size=1.0)
    assert result["voxel_points"] <= result["original_points"]
    assert 0.0 <= result["reduction_ratio"] <= 1.0
