"""
tests/test_udfs_segmentation.py — Segmentation UDF tests.
"""
import pytest
from src.udfs.segmentation import segment_by_height, segment_by_return


def test_segment_by_height_band_count(sample_laz_path):
    result = segment_by_height(sample_laz_path, n_bins=8)
    assert "error" not in result
    assert len(result["bands"]) == 8


def test_segment_by_height_fractions_sum_to_one(sample_laz_path):
    result = segment_by_height(sample_laz_path, n_bins=10)
    total_frac = sum(b["fraction"] for b in result["bands"])
    assert abs(total_frac - 1.0) < 1e-3


def test_segment_by_height_count_matches_total(sample_laz_path):
    result = segment_by_height(sample_laz_path, n_bins=10)
    band_total = sum(b["count"] for b in result["bands"])
    assert band_total == result["total_points"]


def test_segment_by_height_z_range_positive(sample_laz_path):
    result = segment_by_height(sample_laz_path, n_bins=5)
    assert result["z_range_m"] >= 0


def test_segment_by_return_keys(sample_laz_path):
    result = segment_by_return(sample_laz_path)
    if "error" not in result:
        for key in ("first", "last", "single", "intermediate", "total_points"):
            assert key in result


def test_segment_by_return_fractions_valid(sample_laz_path):
    result = segment_by_return(sample_laz_path)
    if "error" not in result:
        for key in ("first", "last", "single", "intermediate"):
            assert 0.0 <= result[key]["fraction"] <= 1.0
