"""
src/udfs/potree.py
Pixeltable UDF for converting LAZ/LAS files to Potree octree format.
Requires PotreeConverter binary (>= 2.x) on PATH or at settings.potree_converter_bin.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pixeltable as pxt

from config import settings


@pxt.udf(return_type=pxt.JsonType())
def convert_to_potree(
    laz_path: str,
    output_name: str | None = None,
    generate_page: bool = True,
) -> dict:
    """
    Convert a LAZ/LAS file to Potree octree format using PotreeConverter.

    Parameters:
        laz_path      — input LAZ/LAS file path
        output_name   — subfolder name inside potree_output_dir (default: stem)
        generate_page — if True, also write a minimal Three.js viewer HTML page

    Returns:
        output_dir: str
        metadata_path: str
        viewer_path: str | None
        point_count: int (from Potree metadata.json)
    """
    src = Path(laz_path)
    name = output_name or src.stem
    out_dir = settings.potree_output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    bin_path = settings.potree_converter_bin
    cmd = [
        str(bin_path),
        str(src),
        "-o", str(out_dir),
        "--output-format", "LAZ",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        return {
            "error": result.stderr.strip() or "PotreeConverter failed",
            "returncode": result.returncode,
        }

    # Parse metadata.json written by PotreeConverter 2.x
    metadata_path = out_dir / "metadata.json"
    point_count = 0
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        point_count = meta.get("points", 0)

    viewer_path: str | None = None
    if generate_page:
        viewer_path = str(out_dir / "index.html")
        _write_viewer_html(viewer_path, name)

    return {
        "output_dir": str(out_dir),
        "metadata_path": str(metadata_path),
        "viewer_path": viewer_path,
        "point_count": point_count,
    }


def _write_viewer_html(path: str, cloud_name: str) -> None:
    """Write a minimal Three.js + Potree viewer HTML page."""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Potree Viewer — {cloud_name}</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ background: #111; color: #eee; font-family: sans-serif; }}
    #potree_render_area {{ width: 100vw; height: 100vh; }}
    #toolbar {{ position: fixed; top: 1rem; left: 1rem; z-index: 100; }}
  </style>
  <!-- Potree 1.8 CDN -->
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/potree@1.8.2/build/potree/potree.css" />
</head>
<body>
  <div id="potree_render_area"></div>
  <div id="toolbar">
    <span>&#9728; {cloud_name}</span>
  </div>

  <script src="https://cdn.jsdelivr.net/npm/three@0.164.1/build/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/potree@1.8.2/build/potree/potree.js"></script>
  <script>
    window.viewer = new Potree.Viewer(document.getElementById("potree_render_area"));
    viewer.setEDLEnabled(true);
    viewer.setFOV(60);
    viewer.setPointBudget(2_000_000);
    viewer.loadGUI(() => {{
      viewer.setLanguage("en");
    }});

    Potree.loadPointCloud("metadata.json", "{cloud_name}", (e) => {{
      viewer.scene.addPointCloud(e.pointcloud);
      const mat = e.pointcloud.material;
      mat.size = 1;
      mat.pointSizeType = Potree.PointSizeType.ADAPTIVE;
      mat.shape = Potree.PointShape.CIRCLE;
      viewer.fitToScreen();
    }});
  </script>
</body>
</html>
"""
    Path(path).write_text(html)
