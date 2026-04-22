"""
tests/test_udfs_embeddings.py — Embedding UDF tests.
"""
import pytest
from src.udfs.embeddings import embed_pointcloud_patch


def test_embed_returns_list(sample_laz_path):
    result = embed_pointcloud_patch(sample_laz_path)
    assert isinstance(result, list)
    assert len(result) == 12   # stats method: 12-D vector


def test_embed_all_floats(sample_laz_path):
    result = embed_pointcloud_patch(sample_laz_path)
    assert all(isinstance(v, float) for v in result)


def test_embed_patch_size_parameter(dense_laz_path):
    r1 = embed_pointcloud_patch(dense_laz_path, patch_size=128)
    r2 = embed_pointcloud_patch(dense_laz_path, patch_size=512)
    # Both should return 12-D vectors
    assert len(r1) == 12
    assert len(r2) == 12


def test_embed_ground_ratio_in_range(sample_laz_path):
    result = embed_pointcloud_patch(sample_laz_path)
    # Last element is ground_ratio proxy
    assert 0.0 <= result[-1] <= 1.0
