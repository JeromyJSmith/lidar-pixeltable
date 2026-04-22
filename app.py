"""
app.py — FastAPI application for the lidar-pixeltable processing API.

Endpoints:
    POST /pointclouds/ingest          — ingest a LAZ file
    GET  /pointclouds                 — list all ingested point clouds
    GET  /pointclouds/{id}            — get a single record
    POST /pointclouds/{id}/analyze    — run full analysis pipeline
    GET  /pointclouds/{id}/potree     — get Potree viewer URL / metadata
    GET  /pointclouds/search          — similarity search via embedding index
    GET  /tiles/{id}                  — list Potree tiles for a point cloud
    GET  /health                      — health check
    WS   /ws/progress/{task_id}       — WebSocket task progress stream
"""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any, Optional

import pixeltable as pxt
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel

from config import settings
from src.functions import ingest_pointcloud, run_full_analysis

# ── App factory ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="LiDAR Pixeltable API",
    version="0.1.0",
    description="LiDAR point cloud processing with Pixeltable, PDAL, Potree, and Three.js",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets (Three.js viewer, etc.)
_static = settings.static_dir
if _static.exists():
    app.mount("/static", StaticFiles(directory=str(_static)), name="static")

# Mount Potree output
_potree = settings.potree_output_dir
if _potree.exists():
    app.mount("/potree", StaticFiles(directory=str(_potree)), name="potree")

# ── In-memory task progress store (replace with Redis for prod) ───────────────
_task_progress: dict[str, dict] = {}

# ── Pydantic models ───────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    file_path: str
    site_name: str = ""
    project_id: str = ""
    crs: str = ""
    extra_meta: Optional[dict[str, Any]] = None


class IngestResponse(BaseModel):
    task_id: str
    file_path: str
    site_name: str
    status: str = "queued"


class AnalysisResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[dict[str, Any]] = None


# ── Background task helpers ───────────────────────────────────────────────────

def _run_analysis_task(task_id: str, laz_path: str) -> None:
    _task_progress[task_id] = {"status": "running", "progress": 0}
    try:
        result = run_full_analysis(laz_path)
        _task_progress[task_id] = {"status": "complete", "progress": 100, "result": result}
    except Exception as exc:
        _task_progress[task_id] = {"status": "error", "error": str(exc)}
        logger.exception(f"Analysis task {task_id} failed")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}


@app.post("/pointclouds/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest, background_tasks: BackgroundTasks) -> dict:
    """
    Ingest a LAZ/LAS file path into Pixeltable.
    The file must already exist on the server filesystem.
    """
    if not Path(req.file_path).exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.file_path}")

    task_id = str(uuid.uuid4())
    _task_progress[task_id] = {"status": "queued"}

    def _do_ingest() -> None:
        try:
            ingest_pointcloud(
                req.file_path,
                site_name=req.site_name,
                project_id=req.project_id,
                crs=req.crs,
                extra_meta=req.extra_meta,
            )
            _task_progress[task_id] = {"status": "complete"}
        except Exception as exc:
            _task_progress[task_id] = {"status": "error", "error": str(exc)}

    background_tasks.add_task(_do_ingest)
    return {
        "task_id": task_id,
        "file_path": req.file_path,
        "site_name": req.site_name or Path(req.file_path).stem,
        "status": "queued",
    }


@app.post("/pointclouds/upload", response_model=IngestResponse)
async def upload(
    file: UploadFile = File(...),
    site_name: str = Query(default=""),
    project_id: str = Query(default=""),
    background_tasks: BackgroundTasks = BackgroundTasks(),
) -> dict:
    """Upload a LAZ/LAS file directly; saves to pointcloud_dir then ingests."""
    dest = settings.pointcloud_dir / (file.filename or "upload.laz")
    dest.write_bytes(await file.read())

    task_id = str(uuid.uuid4())
    _task_progress[task_id] = {"status": "queued"}

    def _do() -> None:
        try:
            ingest_pointcloud(str(dest), site_name=site_name, project_id=project_id)
            _task_progress[task_id] = {"status": "complete"}
        except Exception as exc:
            _task_progress[task_id] = {"status": "error", "error": str(exc)}

    background_tasks.add_task(_do)
    return {
        "task_id": task_id,
        "file_path": str(dest),
        "site_name": site_name or dest.stem,
        "status": "queued",
    }


@app.get("/pointclouds")
async def list_pointclouds(
    project_id: Optional[str] = None,
    site_name: Optional[str] = None,
    limit: int = Query(default=50, le=500),
) -> list[dict]:
    """List ingested point clouds, optionally filtered."""
    try:
        tbl = pxt.get_table("lidar.pointclouds")
        query = tbl.select(
            tbl.file_path,
            tbl.file_name,
            tbl.site_name,
            tbl.project_id,
            tbl.crs,
        )
        if project_id:
            query = query.where(tbl.project_id == project_id)
        if site_name:
            query = query.where(tbl.site_name == site_name)
        return query.limit(limit).collect().to_pandas().to_dict(orient="records")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/pointclouds/{file_name}/analyze", response_model=AnalysisResponse)
async def analyze(file_name: str, background_tasks: BackgroundTasks) -> dict:
    """Trigger full analysis pipeline for a named point cloud."""
    try:
        tbl = pxt.get_table("lidar.pointclouds")
        row = (
            tbl.where(tbl.file_name == file_name)
            .select(tbl.file_path)
            .limit(1)
            .collect()
        )
        if len(row) == 0:
            raise HTTPException(status_code=404, detail=f"'{file_name}' not found")
        laz_path = row["file_path"][0]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    task_id = str(uuid.uuid4())
    background_tasks.add_task(_run_analysis_task, task_id, laz_path)
    return {"task_id": task_id, "status": "queued"}


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict:
    """Poll task status."""
    info = _task_progress.get(task_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, **info}


@app.get("/potree/{cloud_name}", response_class=HTMLResponse)
async def potree_viewer(cloud_name: str) -> str:
    """Serve the Potree viewer HTML for a given cloud name."""
    viewer_path = settings.potree_output_dir / cloud_name / "index.html"
    if not viewer_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Potree viewer not found for '{cloud_name}'. Run analysis first.",
        )
    return viewer_path.read_text()


@app.get("/")
async def root() -> dict:
    return {
        "name": "LiDAR Pixeltable API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }


# ── WebSocket progress stream ─────────────────────────────────────────────────

@app.websocket("/ws/progress/{task_id}")
async def ws_progress(websocket: WebSocket, task_id: str) -> None:
    """Stream task progress updates over WebSocket."""
    await websocket.accept()
    try:
        while True:
            info = _task_progress.get(task_id, {"status": "not_found"})
            await websocket.send_json({"task_id": task_id, **info})
            if info.get("status") in ("complete", "error", "not_found"):
                break
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level=settings.api_log_level,
    )
