"""
tests/test_api.py — FastAPI endpoint tests.
Uses httpx.AsyncClient for async test support.
"""
from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app import app


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="module")
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


@pytest.mark.asyncio
async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_root(client):
    response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "docs" in data


@pytest.mark.asyncio
async def test_ingest_nonexistent_file(client):
    response = await client.post(
        "/pointclouds/ingest",
        json={"file_path": "/nonexistent/file.laz"},
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_ingest_existing_file(client, sample_laz_path):
    response = await client.post(
        "/pointclouds/ingest",
        json={
            "file_path": sample_laz_path,
            "site_name": "api-test-site",
            "project_id": "api-proj",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "task_id" in data
    assert data["status"] == "queued"


@pytest.mark.asyncio
async def test_list_pointclouds(client):
    response = await client.get("/pointclouds")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


@pytest.mark.asyncio
async def test_get_task_not_found(client):
    response = await client.get("/tasks/nonexistent-task-id")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_potree_viewer_not_found(client):
    response = await client.get("/potree/nonexistent-cloud")
    assert response.status_code == 404
