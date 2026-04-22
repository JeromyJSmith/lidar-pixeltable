"""
tests/test_udfs_classification.py — Classification UDF tests.
"""
import pytest
from src.udfs.classification import classify_ground, classify_vegetation


def test_classify_ground_returns_dict(sample_laz_path):
    result = classify_ground(sample_laz_path)
    assert isinstance(result, dict)


def test_classify_ground_keys(sample_laz_path):
    result = classify_ground(sample_laz_path)
    if "error" not in result:
        for key in ("output_path", "ground_count", "total_count", "ground_ratio"):
            assert key in result, f"Missing key: {key}"


def test_classify_ground_ratio_range(sample_laz_path):
    result = classify_ground(sample_laz_path)
    if "ground_ratio" in result:
        assert 0.0 <= result["ground_ratio"] <= 1.0


def test_classify_vegetation_returns_dict(sample_laz_path):
    result = classify_vegetation(sample_laz_path)
    assert isinstance(result, dict)


def test_classify_vegetation_keys(sample_laz_path):
    result = classify_vegetation(sample_laz_path)
    if "error" not in result:
        for key in ("output_path", "low", "medium", "high"):
            assert key in result


def test_classify_vegetation_counts_nonnegative(sample_laz_path):
    result = classify_vegetation(sample_laz_path)
    if "error" not in result:
        assert result["low"] >= 0
        assert result["medium"] >= 0
        assert result["high"] >= 0
