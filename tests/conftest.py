"""
tests/conftest.py — pytest fixtures with Pixeltable test isolation.

Each test session gets a clean, temporary Pixeltable home directory so
tests never touch production data and always start from a blank state.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest


# ── Pixeltable isolation fixture ───────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def pixeltable_test_env(tmp_path_factory):
    """
    Create an isolated Pixeltable environment for the entire test session.
    Sets PIXELTABLE_HOME to a temp dir and resets at teardown.
    """
    pt_home = tmp_path_factory.mktemp("pixeltable_home")
    original = os.environ.get("PIXELTABLE_HOME")
    os.environ["PIXELTABLE_HOME"] = str(pt_home)

    import pixeltable as pxt
    # Force re-init with new home
    pxt.init()

    yield pt_home

    # Teardown
    if original is None:
        os.environ.pop("PIXELTABLE_HOME", None)
    else:
        os.environ["PIXELTABLE_HOME"] = original


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory) -> Path:
    """Return a persistent temp dir for test data files."""
    return tmp_path_factory.mktemp("test_data")


# ── Synthetic LAZ fixture ──────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_laz_path(test_data_dir) -> str:
    """
    Write a minimal synthetic LAS 1.2 / point format 0 file (.laz extension)
    with 1 000 random points and return its path string.

    We use raw LAS (no LAZ compression) but name it .laz for API compatibility.
    Tests that require PDAL will naturally handle uncompressed LAS input.
    """
    path = test_data_dir / "sample.laz"
    _write_synthetic_las(path, n_points=1000)
    return str(path)


@pytest.fixture(scope="session")
def dense_laz_path(test_data_dir) -> str:
    """10 000-point synthetic point cloud for density/statistical tests."""
    path = test_data_dir / "dense.laz"
    _write_synthetic_las(path, n_points=10_000, with_intensity=True)
    return str(path)


def _write_synthetic_las(path: Path, n_points: int = 1000, with_intensity: bool = True) -> None:
    """
    Write a minimal valid LAS 1.2 file.  No external dependencies — pure struct.
    Point Data Record Format 0 (no GPS time, no colour).
    """
    import random

    rng = np.random.default_rng(42)
    xs = rng.uniform(400000.0, 400100.0, n_points)
    ys = rng.uniform(5000000.0, 5000100.0, n_points)
    zs = rng.uniform(1000.0, 1050.0, n_points)
    intensities = rng.integers(0, 65535, n_points, dtype=np.uint16)
    classifications = rng.choice([1, 2, 3, 4, 5], n_points).astype(np.uint8)
    return_numbers = rng.choice([1, 2, 3], n_points).astype(np.uint8)
    num_returns = np.ones(n_points, dtype=np.uint8) * 3

    scale = 0.001
    offset_x, offset_y, offset_z = 400000.0, 5000000.0, 1000.0
    ix = ((xs - offset_x) / scale).astype(np.int32)
    iy = ((ys - offset_y) / scale).astype(np.int32)
    iz = ((zs - offset_z) / scale).astype(np.int32)

    # LAS 1.2 header = 227 bytes
    HEADER_SIZE = 227
    POINT_SIZE = 20  # format 0

    with open(path, "wb") as f:
        # File signature
        f.write(b"LASF")
        # File source ID, global encoding
        f.write(struct.pack("<HH", 0, 0))
        # Project ID (16 bytes)
        f.write(b"\x00" * 16)
        # Version major/minor
        f.write(struct.pack("<BB", 1, 2))
        # System identifier (32 bytes)
        f.write(b"synthetic\x00" + b"\x00" * 22)
        # Generating software (32 bytes)
        f.write(b"lidar-pixeltable-tests\x00" + b"\x00" * 10)
        # File creation day/year
        f.write(struct.pack("<HH", 1, 2024))
        # Header size
        f.write(struct.pack("<H", HEADER_SIZE))
        # Offset to point data
        f.write(struct.pack("<I", HEADER_SIZE))
        # Number of variable length records
        f.write(struct.pack("<I", 0))
        # Point data format, point data record length
        f.write(struct.pack("<BH", 0, POINT_SIZE))
        # Number of point records
        f.write(struct.pack("<I", n_points))
        # Number of points by return (5 * uint32)
        f.write(struct.pack("<5I", n_points, 0, 0, 0, 0))
        # Scale x/y/z
        f.write(struct.pack("<3d", scale, scale, scale))
        # Offset x/y/z
        f.write(struct.pack("<3d", offset_x, offset_y, offset_z))
        # Max/min x/y/z
        f.write(struct.pack("<6d",
            float(xs.max()), float(xs.min()),
            float(ys.max()), float(ys.min()),
            float(zs.max()), float(zs.min()),
        ))

        assert f.tell() == HEADER_SIZE, f"Header size mismatch: {f.tell()} != {HEADER_SIZE}"

        # Point records (format 0: X Y Z Intensity ReturnBits ClassFlags ScanAngle UserData PointSourceID)
        for i in range(n_points):
            ret_bits = return_numbers[i] | (num_returns[i] << 3)
            f.write(struct.pack(
                "<iiiHBBbbH",
                int(ix[i]), int(iy[i]), int(iz[i]),
                int(intensities[i]),
                int(ret_bits),
                int(classifications[i]),
                0,   # scan angle rank
                0,   # user data
                0,   # point source ID
            ))
