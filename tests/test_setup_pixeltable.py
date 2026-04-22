"""
tests/test_setup_pixeltable.py — Schema setup tests with Pixeltable isolation.
"""
import pytest
import pixeltable as pxt


def test_setup_creates_directory(pixeltable_test_env):
    """setup() should create the 'lidar' directory."""
    from setup_pixeltable import setup
    setup()
    dirs = pxt.list_dirs()
    assert any("lidar" in str(d) for d in dirs)


def test_setup_creates_pointclouds_table(pixeltable_test_env):
    from setup_pixeltable import setup
    setup()
    tbl = pxt.get_table("lidar.pointclouds")
    assert tbl is not None


def test_setup_creates_projects_table(pixeltable_test_env):
    from setup_pixeltable import setup
    setup()
    tbl = pxt.get_table("lidar.projects")
    assert tbl is not None


def test_setup_creates_tiles_table(pixeltable_test_env):
    from setup_pixeltable import setup
    setup()
    tbl = pxt.get_table("lidar.tiles")
    assert tbl is not None


def test_setup_idempotent(pixeltable_test_env):
    """Running setup() twice should not raise."""
    from setup_pixeltable import setup
    setup()
    setup()   # second call should be a no-op


def test_pointclouds_table_has_expected_columns(pixeltable_test_env):
    from setup_pixeltable import setup
    setup()
    tbl = pxt.get_table("lidar.pointclouds")
    col_names = {c.name for c in tbl.columns}
    expected = {"file_path", "file_name", "site_name", "project_id", "crs"}
    assert expected.issubset(col_names), f"Missing columns: {expected - col_names}"


def test_insert_and_query_roundtrip(pixeltable_test_env, sample_laz_path):
    from setup_pixeltable import setup
    setup()
    tbl = pxt.get_table("lidar.pointclouds")
    tbl.insert([{
        "file_path": sample_laz_path,
        "file_name": "sample.laz",
        "site_name": "test-site",
        "project_id": "proj-001",
        "crs": "EPSG:4326",
    }])
    rows = (
        tbl.where(tbl.site_name == "test-site")
        .select(tbl.file_path, tbl.site_name)
        .collect()
    )
    assert len(rows) == 1
    assert rows["site_name"][0] == "test-site"
