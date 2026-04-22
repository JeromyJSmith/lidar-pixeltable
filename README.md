# lidar-pixeltable

LiDAR point cloud processing pipeline built on **Pixeltable**, **PDAL**, **Potree**, and **Three.js**.

```
lidar-pixeltable/
├── src/
│   ├── __init__.py
│   ├── functions.py          # high-level pipeline helpers + UDF re-exports
│   └── udfs/
│       ├── __init__.py       # UDF registry
│       ├── classification.py # ground / vegetation (PDAL SMRF + HAG)
│       ├── density.py        # point density + voxel density
│       ├── embeddings.py     # 12-D vector embedding for similarity search
│       ├── geometry.py       # bbox / centroid / convex hull
│       ├── intensity.py      # normalise + histogram
│       ├── normals.py        # Open3D surface normal estimation
│       ├── potree.py         # PotreeConverter wrapper + Three.js viewer
│       └── segmentation.py   # height bands + return number
├── tests/
│   ├── conftest.py           # Pixeltable test isolation + synthetic LAS fixtures
│   ├── test_api.py
│   ├── test_setup_pixeltable.py
│   ├── test_udfs_classification.py
│   ├── test_udfs_density.py
│   ├── test_udfs_embeddings.py
│   ├── test_udfs_geometry.py
│   ├── test_udfs_intensity.py
│   └── test_udfs_segmentation.py
├── scripts/
│   └── ingest_batch.py       # CLI batch ingest
├── potree/
│   └── output/               # PotreeConverter output (gitignored)
├── static/
│   └── js/                   # Three.js + Potree static assets
├── app.py                    # FastAPI application
├── config.py                 # pydantic-settings configuration
├── setup_pixeltable.py       # idempotent schema setup
├── requirements.txt
├── pytest.ini
└── .env.template
```

## Quick start

```bash
# 1. Clone & install
git clone https://github.com/JeromyJSmith/lidar-pixeltable.git
cd lidar-pixeltable
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.template .env
# edit .env with your paths / API keys

# 3. Set up Pixeltable schema
python setup_pixeltable.py

# 4. Start the API
uvicorn app:app --reload --port 8000

# 5. Run tests
pytest
```

## Architecture

### Pixeltable tables

| Table | Purpose |
|---|---|
| `lidar.projects` | Site / project registry |
| `lidar.pointclouds` | Base table with computed UDF columns |
| `lidar.tiles` | Potree tile metadata |
| `lidar.analysis_view` | Flattened view of key derived fields |

### UDFs

All UDFs are registered as `@pxt.udf` decorators and can be used as
Pixeltable compute columns or called directly.

| Module | UDFs |
|---|---|
| `classification` | `classify_ground`, `classify_vegetation` |
| `density` | `compute_point_density`, `compute_voxel_density` |
| `embeddings` | `embed_pointcloud_patch` |
| `geometry` | `compute_bbox`, `compute_centroid`, `compute_convex_hull` |
| `intensity` | `normalise_intensity`, `intensity_histogram` |
| `normals` | `estimate_normals` |
| `potree` | `convert_to_potree` |
| `segmentation` | `segment_by_height`, `segment_by_return` |

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/pointclouds/ingest` | Ingest LAZ by file path |
| `POST` | `/pointclouds/upload` | Upload LAZ binary |
| `GET` | `/pointclouds` | List all point clouds |
| `POST` | `/pointclouds/{name}/analyze` | Trigger full analysis |
| `GET` | `/tasks/{task_id}` | Poll task status |
| `GET` | `/potree/{cloud_name}` | Potree Three.js viewer |
| `WS` | `/ws/progress/{task_id}` | WebSocket progress stream |

## Testing

Tests use **Pixeltable test isolation** — each session gets a clean
temporary `PIXELTABLE_HOME` directory. Synthetic LAS fixtures are
generated in-memory with no external data dependencies.

```bash
pytest --cov=src --cov-report=html
```

## Dependencies

- [Pixeltable](https://github.com/pixeltable/pixeltable) — multimodal AI data platform
- [PDAL](https://pdal.io) — point cloud processing pipeline
- [Open3D](http://www.open3d.org) — 3D geometry (normals, visualisation)
- [PotreeConverter](https://github.com/potree/PotreeConverter) — octree tiling (native binary, install separately)
- [Three.js](https://threejs.org) r164 — WebGL viewer
- [FastAPI](https://fastapi.tiangolo.com) — REST + WebSocket API
- [DuckDB](https://duckdb.org) — local OLAP analytics
