import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from invoice_pipeline.api.main import app
from invoice_pipeline.api.routers import health
from invoice_pipeline.queue.pool import get_redis_pool
from invoice_pipeline.storage.client import get_s3_client


@pytest.fixture
def client():
    # no `with`: lifespan (and its Redis / S3 connections) never runs
    app.dependency_overrides[get_redis_pool] = lambda: object()
    app.dependency_overrides[get_s3_client] = lambda: object()
    yield TestClient(app)
    app.dependency_overrides.clear()


def _checks(
    monkeypatch,
    *,
    db_ok: bool = True,
    redis_ok: bool = True,
    storage_ok: bool = True,
    delay: float = 0,
):
    async def db(timeout):
        await asyncio.sleep(delay)
        return db_ok

    async def redis(timeout, pool):
        await asyncio.sleep(delay)
        return redis_ok

    async def storage(timeout, s3_client):
        await asyncio.sleep(delay)
        return storage_ok

    monkeypatch.setattr(health, "is_database_reachable", db)
    monkeypatch.setattr(health, "is_redis_reachable", redis)
    monkeypatch.setattr(health, "is_storage_reachable", storage)


def test_all_up_returns_200(client, monkeypatch):
    _checks(monkeypatch)

    r = client.get("/health")

    assert r.status_code == 200
    assert r.json() == {"database": "ok", "redis": "ok", "storage": "ok"}


@pytest.mark.parametrize(
    "down, body",
    [
        ("db_ok", {"database": "unavailable", "redis": "ok", "storage": "ok"}),
        ("redis_ok", {"database": "ok", "redis": "unavailable", "storage": "ok"}),
        ("storage_ok", {"database": "ok", "redis": "ok", "storage": "unavailable"}),
    ],
    ids=["db_down", "redis_down", "storage_down"],
)
def test_any_dependency_down_returns_503_with_per_dependency_body(
    client, monkeypatch, down, body
):
    _checks(monkeypatch, **{down: False})

    r = client.get("/health")

    assert r.status_code == 503
    assert r.json() == body


def test_everything_down_reports_every_dependency(client, monkeypatch):
    _checks(monkeypatch, db_ok=False, redis_ok=False, storage_ok=False)

    r = client.get("/health")

    assert r.status_code == 503
    assert set(r.json().values()) == {"unavailable"}


def test_checks_run_concurrently(client, monkeypatch):
    # sequential would take 3 * 0.3s; compose's 3s healthcheck budget depends on this
    _checks(monkeypatch, delay=0.3)

    start = time.monotonic()
    client.get("/health")

    assert time.monotonic() - start < 0.5


def test_health_check_budget_fits_compose_timeout():
    assert health.HEALTH_CHECK_TIMEOUT_S < 3
