import asyncio

from arq import ArqRedis
from fastapi import APIRouter, Depends, Response
from types_aiobotocore_s3 import S3Client
from invoice_pipeline.api.schema.responses import HealthResponse, HealthStatus
from invoice_pipeline.config import HEALTH_CHECK_TIMEOUT_S
from invoice_pipeline.db.engine import is_database_reachable
from invoice_pipeline.queue.pool import get_redis_pool, is_redis_reachable
from invoice_pipeline.storage.client import get_s3_client
from invoice_pipeline.storage.operations import is_storage_reachable


router = APIRouter(tags=["health"])


def _check_health_status(ok: bool) -> HealthStatus:
    if ok:
        return "ok"
    return "unavailable"


@router.get("/health")
async def get_health(
    response: Response,
    pool: ArqRedis = Depends(get_redis_pool),
    s3_client: S3Client = Depends(get_s3_client),
) -> HealthResponse:
    db_ok, redis_ok, storage_ok = await asyncio.gather(
        is_database_reachable(HEALTH_CHECK_TIMEOUT_S),
        is_redis_reachable(HEALTH_CHECK_TIMEOUT_S, pool=pool),
        is_storage_reachable(HEALTH_CHECK_TIMEOUT_S, s3_client=s3_client),
    )
    response.status_code = 200 if db_ok and redis_ok and storage_ok else 503
    return HealthResponse(
        database=_check_health_status(db_ok),
        redis=_check_health_status(redis_ok),
        storage=_check_health_status(storage_ok),
    )
