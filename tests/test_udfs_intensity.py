"""
tests/test_udfs_intensity.py — Intensity UDF tests.
"""
import pytest
from src.udfs.intensity import normalise_intensity, intensity_histogram


@pytest.mark.parametrize("method", ["minmax", "zscore", "percentile"])
def test_normalise_intensity_methods(dense_laz_path, method):
    result = normalise_intensity(dense_laz_path, method=method)
    assert "error" not in result
    assert result["method"] == method
    assert result["total_points"] > 0


def test_normalise_intensity_minmax_bounds(dense_laz_path):
    result = normalise_intensity(dense_laz_path, method="minmax")
    assert result["min"] >= 0.0
    assert result["max"] <= 1.0 + 1e-6


def test_normalise_intensity_unknown_method(sample_laz_path):
    result = normalise_intensity(sample_laz_path, method="unknown")
    assert "error" in result


def test_intensity_histogram_keys(dense_laz_path):
    result = intensity_histogram(dense_laz_path, bins=32)
    assert "error" not in result
    assert "bin_edges" in result
    assert "counts" in result
    assert len(result["bin_edges"]) == 33   # bins + 1
    assert len(result["counts"]) == 32


def test_intensity_histogram_counts_sum(dense_laz_path):
    result = intensity_histogram(dense_laz_path, bins=64)
    assert sum(result["counts"]) == result["total_points"]
