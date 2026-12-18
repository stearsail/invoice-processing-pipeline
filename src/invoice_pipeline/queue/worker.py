import asyncio
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta

import aioboto3
from arq import Retry, cron
from arq.connections import RedisSettings
from arq.jobs import Job as ArqJob, JobStatus
from langfuse import get_client, propagate_attributes
from langfuse.api import ScoreDataType
from sqlalchemy.exc import OperationalError
from invoice_pipeline.logging_config import setup_logging
from invoice_pipeline.storage.client import build_s3_client
from types_aiobotocore_s3 import S3Client
from invoice_pipeline.storage.operations import (
    delete_uploads_s3,
    get_upload_s3,
    list_uploads_s3,
)
from invoice_pipeline.workflow.error_categories import categorize_error
from invoice_pipeline import config
import logging
from invoice_pipeline.workflow.runner import ExtractionResult, run_extraction
from invoice_pipeline.db.engine import session_factory
from invoice_pipeline.db.operations import (
    mark_job_orphaned,
    query_extractions,
    query_file_keys,
    query_pending_jobs,
    update_job,
)
from invoice_pipeline.config import (
    JOB_TIMEOUT_S,
    EXTRACTION_DEADLINE_S,
    WORKER_HEALTH_CHECK_INTERVAL_S,
)
from invoice_pipeline.queue.jobs import arq_job_id

logger = logging.getLogger(__name__)
ORPHANED_ERROR = "orphaned: no queued, deferred or running worker job"


async def _set_status(
    job_id: int, status: str, attempts: int, error: str | None = None
):
    async with session_factory() as session:
        await update_job(
            session,
            job_id=job_id,
            status_update=status,
            attempts_update=attempts,
            error_update=error,
        )


def _describe_error(exc: BaseException) -> str:
    # str() alone loses information: str(TimeoutError()) is "", which would
    # store a timed-out job as an error with a blank message
    message = str(exc)
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


async def _run_extraction_job(
    s3_client: S3Client, job_id: int, key: str, trace_id: str | None
) -> ExtractionResult:
    img = await get_upload_s3(s3_client=s3_client, key=key)
    return await run_extraction(job_id=job_id, img=img, trace_id=trace_id)


async def process_job(ctx, job_id, key):
    try:
        async with session_factory() as session:
            extractions = await query_extractions(session, job_id)
        if extractions:
            logger.info("Job %s already has extractions, skipping", job_id)
            status = (
                "complete"
                if any(e.is_final for e in extractions)
                else "extraction_failed"
            )
            error = (
                "; ".join(e.parse_error for e in extractions)
                if status == "extraction_failed"
                else None
            )
            await _set_status(
                job_id,
                status=status,
                attempts=ctx["job_try"],
                error=error,
            )
            return
        with (
            get_client().start_as_current_observation(
                as_type="span", name="extraction_process_job"
            ) as span,
            propagate_attributes(
                session_id=str(job_id), metadata={"attempt": ctx["job_try"]}
            ),
        ):
            trace_id = get_client().get_current_trace_id()
            async with asyncio.timeout(EXTRACTION_DEADLINE_S):
                result = await _run_extraction_job(
                    ctx["s3_client"], job_id, key, trace_id
                )
            span.update(output=result.status)
            span.score_trace(
                name="final_extractor",
                value=result.final_extractor or "none",
                data_type=ScoreDataType.CATEGORICAL,
            )
            # a 0 for a run with nothing to reconcile would drag the average down
            if result.issue_count is not None:
                span.score_trace(
                    name="reconciliation_issues",
                    value=result.issue_count,
                    data_type=ScoreDataType.NUMERIC,
                )
    except Exception as e:
        if (
            ctx["job_try"] < WorkerSettings.max_tries
            and categorize_error(e) == "connectivity"
        ):
            async with session_factory() as session:
                try:
                    await update_job(
                        session,
                        job_id=job_id,
                        status_update="retrying",
                        error_update=_describe_error(e),
                        attempts_update=ctx["job_try"],
                    )
                except OperationalError:
                    logger.exception(
                        "Could not record retrying status for job %s", job_id
                    )
            raise Retry(defer=ctx["job_try"] * 20)
        else:
            logger.exception(
                "Extraction job %s failed permanently, reason: %s", job_id, e
            )
            await _set_status(
                job_id,
                status="error",
                attempts=ctx["job_try"],
                error=_describe_error(e),
            )
            return
    await _set_status(
        job_id, status=result.status, attempts=ctx["job_try"], error=result.error
    )


async def reap_orphaned_jobs(ctx, grace: timedelta = config.JOB_REAPER_GRACE) -> int:
    cutoff = datetime.now(UTC) - grace
    reaped = 0
    async with session_factory() as session:
        for job in await query_pending_jobs(session, created_before=cutoff):
            job_id, previous_status = job.id, job.status
            status = await ArqJob(arq_job_id(job_id), ctx["redis"]).status()
            if status == JobStatus.not_found:
                if await mark_job_orphaned(session, job_id, ORPHANED_ERROR):
                    reaped += 1
                    logger.warning(
                        "Reaped orphaned job %s (was %s)", job_id, previous_status
                    )
            elif status == JobStatus.complete:
                # unreachable with keep_result = 0
                logger.error(
                    "Job %s has a stored arq result; check keep_result", job.id
                )
    return reaped


async def cleanup_orphaned_uploads(
    ctx, grace: timedelta = config.ORPHAN_UPLOAD_GRACE
) -> int:
    cutoff = datetime.now(UTC) - grace
    total_deleted = 0
    total_failed = 0
    async for keys in list_uploads_s3(ctx["s3_client"], cutoff):
        async with session_factory() as session:
            known_keys = await query_file_keys(session, keys)
        orphans = keys - set(known_keys)
        failed_keys = await delete_uploads_s3(ctx["s3_client"], list(orphans))
        deleted = len(orphans) - len(failed_keys)
        total_deleted += deleted
        total_failed += len(failed_keys)
    logger.info("Total successful S3 Object deletions: %s", total_deleted)
    logger.info("Total failed S3 Object deletions: %s", total_failed)
    return total_deleted


async def startup(ctx):
    setup_logging()
    config.get_s3_bucket()  # fail at boot, not at the first job
    stack = AsyncExitStack()
    session = aioboto3.Session()
    s3_client = await stack.enter_async_context(
        build_s3_client(session, endpoint_url=config.S3_ENDPOINT_URL),
    )
    lf_client = get_client()
    ctx["s3_client"] = s3_client
    ctx["stack"] = stack
    stack.callback(lf_client.shutdown)


async def shutdown(ctx) -> None:
    await ctx["stack"].aclose()


class WorkerSettings:
    redis_settings = RedisSettings(host=config.REDIS_HOST, port=config.REDIS_PORT)
    on_startup = startup
    on_shutdown = shutdown
    functions = [process_job]
    cron_jobs = [
        cron(reap_orphaned_jobs, minute=set(range(0, 60, 5)), run_at_startup=True),
        cron(cleanup_orphaned_uploads, hour=3, minute=0, run_at_startup=False),
    ]
    max_tries = 3
    keep_result = 0
    job_timeout = JOB_TIMEOUT_S
    health_check_interval = WORKER_HEALTH_CHECK_INTERVAL_S
