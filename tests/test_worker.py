import asyncio
import logging
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import openai
import pytest
from arq import Retry
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError
from arq.jobs import JobStatus
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from invoice_pipeline.workflow.runner import ExtractionResult
from invoice_pipeline import config
from invoice_pipeline.api.routers.ledger import retry_job
from invoice_pipeline.db.models import Extraction
from invoice_pipeline.db.operations import (
    create_jobs,
    query_job,
    update_job,
    write_extractions,
)
from invoice_pipeline.queue import worker
from invoice_pipeline.queue.jobs import arq_job_id


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def in_memory_session_factory(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(worker, "session_factory", factory)
    yield factory
    await engine.dispose()


async def _make_job(
    in_memory_session_factory,
    file_key: str = "a1b2c3d4.png",
    age: timedelta = timedelta(days=1),
):
    # old by default, so the reaper's grace period doesn't hide the job
    async with in_memory_session_factory() as session:
        [job] = await create_jobs(session, [file_key])
        job.created_at = datetime.now(UTC) - age
        await session.commit()
        return job


# stands in for the client startup() puts in the worker-wide ctx
_S3 = object()


def _job_ctx(job_try: int) -> dict:
    # arq gives each job a copy of the worker ctx plus per-job values like job_try
    return {"s3_client": _S3, "job_try": job_try}


@pytest.fixture(autouse=True)
def stored_image(monkeypatch):
    # the job's image as the bucket returns it; tests can swap the behaviour
    download = AsyncMock(return_value=b"image-bytes")
    monkeypatch.setattr(worker, "get_upload_s3", download)
    return download


@pytest.mark.anyio
async def test_run_extraction_job_downloads_the_key_and_extracts_its_bytes(
    monkeypatch, stored_image
):
    fake_run = AsyncMock(return_value=ExtractionResult(status="complete"))
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker._run_extraction_job(_S3, 7, "uploads/a1b2.png", "t1")

    stored_image.assert_awaited_once_with(s3_client=_S3, key="uploads/a1b2.png")
    fake_run.assert_awaited_once_with(job_id=7, img=b"image-bytes", trace_id="t1")


@pytest.mark.anyio
async def test_process_job_reads_the_jobs_file_key_with_the_worker_client(
    in_memory_session_factory, monkeypatch, stored_image
):
    job = await _make_job(in_memory_session_factory, file_key="uploads/x.png")
    monkeypatch.setattr(
        worker,
        "run_extraction",
        AsyncMock(return_value=ExtractionResult(status="complete")),
    )

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    stored_image.assert_awaited_once_with(s3_client=_S3, key="uploads/x.png")


@pytest.mark.anyio
async def test_process_job_marks_complete_on_success(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    monkeypatch.setattr(
        worker,
        "run_extraction",
        AsyncMock(return_value=ExtractionResult(status="complete")),
    )

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "complete"
    assert updated.error is None
    assert updated.attempts == 1


@pytest.mark.anyio
async def test_process_job_marks_extraction_failed_when_no_invoice_extracted(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    monkeypatch.setattr(
        worker,
        "run_extraction",
        AsyncMock(
            return_value=ExtractionResult(
                status="extraction_failed",
                error="Extraction failed entirely — unknown: no invoice to reconcile",
            )
        ),
    )

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "extraction_failed"
    assert "Extraction failed entirely" in updated.error


class _FakeSpan:
    # records what the worker reports to Langfuse
    def __init__(self):
        self.output = None
        self.scores = {}

    def update(self, **kwargs):
        self.output = kwargs.get("output")
        return self

    def score_trace(self, *, name, value, **kwargs):
        self.scores[name] = (value, kwargs.get("data_type"))


def _traced(monkeypatch) -> tuple[_FakeSpan, MagicMock, list[dict]]:
    span, client, propagated = _FakeSpan(), MagicMock(), []
    client.start_as_current_observation.return_value = nullcontext(span)
    monkeypatch.setattr(worker, "get_client", lambda: client)

    def _propagate(**attributes):
        propagated.append(attributes)
        return nullcontext()

    monkeypatch.setattr(worker, "propagate_attributes", _propagate)
    return span, client, propagated


@pytest.mark.anyio
async def test_successful_run_scores_its_final_extractor_and_issue_count(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    span, _, _ = _traced(monkeypatch)
    result = ExtractionResult(
        status="complete", final_extractor="frontier", issue_count=2
    )
    monkeypatch.setattr(worker, "run_extraction", AsyncMock(return_value=result))

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    assert span.output == "complete"
    assert span.scores == {
        "final_extractor": ("frontier", "CATEGORICAL"),
        "reconciliation_issues": (2, "NUMERIC"),
    }


@pytest.mark.anyio
async def test_total_failure_scores_no_extractor_and_no_issue_count(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    span, _, _ = _traced(monkeypatch)
    result = ExtractionResult(status="extraction_failed", error="invalid_output: x")
    monkeypatch.setattr(worker, "run_extraction", AsyncMock(return_value=result))

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    # nothing was reconciled, so an issue count of 0 would read as a clean invoice
    assert span.scores == {"final_extractor": ("none", "CATEGORICAL")}


@pytest.mark.anyio
async def test_each_attempt_is_traced_with_the_job_as_its_session(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    _, client, propagated = _traced(monkeypatch)
    result = ExtractionResult(status="complete")
    monkeypatch.setattr(worker, "run_extraction", AsyncMock(return_value=result))

    await worker.process_job(_job_ctx(2), job.id, job.file_key)

    client.start_as_current_observation.assert_called_once()
    # the SDK drops a session id that isn't a string
    assert propagated == [{"session_id": str(job.id), "metadata": {"attempt": 2}}]


@pytest.mark.anyio
async def test_the_open_spans_trace_id_reaches_the_extraction(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    _, client, _ = _traced(monkeypatch)
    client.get_current_trace_id.return_value = "a" * 32
    fake_run = AsyncMock(return_value=ExtractionResult(status="complete"))
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    assert fake_run.await_args.kwargs["trace_id"] == "a" * 32


@pytest.mark.anyio
async def test_trace_id_is_none_when_tracing_is_off(
    in_memory_session_factory, monkeypatch
):
    # the real client, switched off by conftest: span.trace_id would be 32 zeros here
    job = await _make_job(in_memory_session_factory)
    fake_run = AsyncMock(return_value=ExtractionResult(status="complete"))
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    assert fake_run.await_args.kwargs["trace_id"] is None


@pytest.mark.anyio
async def test_a_rerun_that_skips_extraction_opens_no_trace(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    await _with_extractions(in_memory_session_factory, job, final=True)
    _, client, _ = _traced(monkeypatch)

    await worker.process_job(_job_ctx(2), job.id, job.file_key)

    client.start_as_current_observation.assert_not_called()


_REQUEST = httpx.Request("POST", "http://vllm.test/v1/chat/completions")

_RETRYABLE = {
    "specialist_unreachable": openai.APIConnectionError(request=_REQUEST),
    "specialist_timeout": openai.APITimeoutError(request=_REQUEST),
    "frontier_unreachable": anthropic.APIConnectionError(request=_REQUEST),
    "deadline": TimeoutError(),
    "db_down": OperationalError("SELECT 1", {}, Exception("connection refused")),
}

# storage failures happen in the download, before any model is called
_STORAGE_RETRYABLE = {
    "storage_unreachable": EndpointConnectionError(endpoint_url="http://rustfs:9000"),
    "storage_read_timeout": ReadTimeoutError(endpoint_url="http://rustfs:9000"),
}
_STORAGE_NOT_RETRYABLE = {
    "object_missing": ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "gone"}}, "GetObject"
    ),
}

_NOT_RETRYABLE = {
    "bug": TypeError("missing 1 required positional argument"),
    "bug_key": KeyError("ledger_entry_id"),
    "duplicate_entry": IntegrityError("INSERT", {}, Exception("uq_ledgerentry_job_id")),
    "unexpected": RuntimeError("something unexpected"),
    "wrong_api_key": openai.AuthenticationError(
        "invalid key", response=httpx.Response(401, request=_REQUEST), body=None
    ),
}


def _failing_extraction(monkeypatch, exc):
    monkeypatch.setattr(worker, "run_extraction", AsyncMock(side_effect=exc))


@pytest.mark.anyio
@pytest.mark.parametrize("exc", _RETRYABLE.values(), ids=_RETRYABLE.keys())
async def test_process_job_retries_transient_failures_while_tries_remain(
    in_memory_session_factory, monkeypatch, exc
):
    job = await _make_job(in_memory_session_factory)
    _failing_extraction(monkeypatch, exc)

    with pytest.raises(Retry):
        await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "retrying"
    assert updated.attempts == 1
    assert updated.error.startswith(type(exc).__name__)


@pytest.mark.anyio
@pytest.mark.parametrize("exc", _NOT_RETRYABLE.values(), ids=_NOT_RETRYABLE.keys())
async def test_process_job_fails_fast_on_non_transient_errors(
    in_memory_session_factory, monkeypatch, caplog, exc
):
    job = await _make_job(in_memory_session_factory)
    _failing_extraction(monkeypatch, exc)

    # first try, tries remain: must not retry
    with caplog.at_level(logging.ERROR, logger=worker.__name__):
        await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "error"
    assert updated.attempts == 1
    assert updated.error.startswith(type(exc).__name__)
    assert "failed permanently" in caplog.text


@pytest.mark.anyio
async def test_process_job_marks_error_when_tries_are_exhausted(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    _failing_extraction(monkeypatch, _RETRYABLE["specialist_unreachable"])
    last_try = worker.WorkerSettings.max_tries

    await worker.process_job(_job_ctx(last_try), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "error"
    assert updated.attempts == last_try
    assert updated.error.startswith("APIConnectionError")


@pytest.mark.anyio
async def test_process_job_still_retries_when_the_retrying_write_hits_a_dead_db(
    in_memory_session_factory, monkeypatch, caplog
):
    job = await _make_job(in_memory_session_factory)
    _failing_extraction(monkeypatch, _RETRYABLE["db_down"])
    monkeypatch.setattr(
        worker, "update_job", AsyncMock(side_effect=_RETRYABLE["db_down"])
    )

    with caplog.at_level(logging.ERROR, logger=worker.__name__):
        with pytest.raises(Retry):
            await worker.process_job(_job_ctx(1), job.id, job.file_key)

    assert f"Could not record retrying status for job {job.id}" in caplog.text


@pytest.mark.anyio
async def test_process_job_does_not_swallow_a_non_db_error_from_the_retrying_write(
    in_memory_session_factory, monkeypatch
):
    # only a dead DB is tolerated there; anything else is a bug and must surface
    job = await _make_job(in_memory_session_factory)
    _failing_extraction(monkeypatch, _RETRYABLE["specialist_unreachable"])
    monkeypatch.setattr(worker, "update_job", AsyncMock(side_effect=TypeError("bug")))

    with pytest.raises(TypeError):
        await worker.process_job(_job_ctx(1), job.id, job.file_key)


def _fake_arq(monkeypatch, statuses: dict[str, JobStatus], on_status=None):
    asked = []

    class FakeArqJob:
        def __init__(self, job_id, redis):
            self.job_id = job_id

        async def status(self):
            asked.append(self.job_id)
            if on_status is not None:
                await on_status(self.job_id)
            return statuses.get(self.job_id, JobStatus.not_found)

    monkeypatch.setattr(worker, "ArqJob", FakeArqJob)
    return asked


async def _job_with_status(factory, status: str, attempts: int = 1):
    job = await _make_job(factory, file_key=f"{status}-{attempts}.png")
    async with factory() as session:
        return await update_job(
            session, job_id=job.id, status_update=status, attempts_update=attempts
        )


async def _status_of(factory, job_id: int) -> str:
    async with factory() as session:
        return (await query_job(session, job_id)).status


_CTX = {"redis": object()}


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["pending", "retrying"])
async def test_reaper_marks_orphaned_jobs_as_error(
    in_memory_session_factory, monkeypatch, status
):
    job = await _job_with_status(in_memory_session_factory, status, attempts=2)
    _fake_arq(monkeypatch, {})

    reaped = await worker.reap_orphaned_jobs(_CTX)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert reaped == 1
    assert updated.status == "error"
    assert updated.error == worker.ORPHANED_ERROR
    assert updated.attempts == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status, arq_status",
    [
        ("pending", JobStatus.queued),
        ("pending", JobStatus.in_progress),
        ("retrying", JobStatus.deferred),
        ("retrying", JobStatus.in_progress),
    ],
)
async def test_reaper_leaves_jobs_arq_still_has(
    in_memory_session_factory, monkeypatch, status, arq_status
):
    job = await _job_with_status(in_memory_session_factory, status)
    _fake_arq(monkeypatch, {arq_job_id(job.id): arq_status})

    reaped = await worker.reap_orphaned_jobs(_CTX)

    assert reaped == 0
    assert await _status_of(in_memory_session_factory, job.id) == status


@pytest.mark.anyio
async def test_reaper_looks_up_each_pending_job_by_its_derived_arq_id(
    in_memory_session_factory, monkeypatch
):
    pending = await _job_with_status(in_memory_session_factory, "pending")
    retrying = await _job_with_status(in_memory_session_factory, "retrying")
    for final in ["complete", "extraction_failed", "error"]:
        await _job_with_status(in_memory_session_factory, final)
    asked = _fake_arq(monkeypatch, {})

    await worker.reap_orphaned_jobs(_CTX)

    # finished jobs are never even looked up
    assert sorted(asked) == sorted([arq_job_id(pending.id), arq_job_id(retrying.id)])


@pytest.mark.anyio
async def test_reaper_does_not_overwrite_a_job_the_worker_finished_mid_sweep(
    in_memory_session_factory, monkeypatch
):
    job = await _job_with_status(in_memory_session_factory, "pending")

    async def worker_finishes_first(_arq_id):
        async with in_memory_session_factory() as session:
            await update_job(
                session, job_id=job.id, status_update="complete", attempts_update=1
            )

    _fake_arq(monkeypatch, {}, on_status=worker_finishes_first)

    reaped = await worker.reap_orphaned_jobs(_CTX)

    assert reaped == 0
    assert await _status_of(in_memory_session_factory, job.id) == "complete"


@pytest.mark.anyio
async def test_reaper_flags_but_does_not_reap_a_job_with_a_stored_arq_result(
    in_memory_session_factory, monkeypatch, caplog
):
    job = await _job_with_status(in_memory_session_factory, "pending")
    _fake_arq(monkeypatch, {arq_job_id(job.id): JobStatus.complete})

    with caplog.at_level(logging.ERROR, logger=worker.__name__):
        reaped = await worker.reap_orphaned_jobs(_CTX)

    assert reaped == 0
    assert await _status_of(in_memory_session_factory, job.id) == "pending"
    assert "keep_result" in caplog.text


@pytest.mark.anyio
async def test_reaper_sweeps_a_mix_and_counts_only_what_it_reaped(
    in_memory_session_factory, monkeypatch, caplog
):
    orphan_a = await _job_with_status(in_memory_session_factory, "pending")
    orphan_b = await _job_with_status(in_memory_session_factory, "retrying", 2)
    alive = await _job_with_status(in_memory_session_factory, "pending", 3)
    done = await _job_with_status(in_memory_session_factory, "complete")
    _fake_arq(monkeypatch, {arq_job_id(alive.id): JobStatus.queued})

    with caplog.at_level(logging.WARNING, logger=worker.__name__):
        reaped = await worker.reap_orphaned_jobs(_CTX)

    assert reaped == 2
    statuses = {
        j.id: await _status_of(in_memory_session_factory, j.id)
        for j in [orphan_a, orphan_b, alive, done]
    }
    assert statuses == {
        orphan_a.id: "error",
        orphan_b.id: "error",
        alive.id: "pending",
        done.id: "complete",
    }
    # the log names the status the row had, not the one just written
    assert f"Reaped orphaned job {orphan_b.id} (was retrying)" in caplog.text


@pytest.mark.anyio
async def test_reaped_job_can_be_retried_from_the_ledger(
    in_memory_session_factory, monkeypatch
):
    job = await _job_with_status(in_memory_session_factory, "pending")
    _fake_arq(monkeypatch, {})
    await worker.reap_orphaned_jobs(_CTX)
    pool = AsyncMock()

    async with in_memory_session_factory() as session:
        response = await retry_job(job_id=job.id, session=session, pool=pool)

    assert response.status == "pending"
    pool.enqueue_job.assert_awaited_once_with(
        "process_job", job.id, job.file_key, _job_id=arq_job_id(job.id)
    )


@pytest.mark.anyio
async def test_reaper_leaves_a_job_that_may_not_be_enqueued_yet(
    in_memory_session_factory, monkeypatch
):
    # upload commits the whole batch before it enqueues the first job
    fresh = await _make_job(in_memory_session_factory, age=timedelta(0))
    old = await _make_job(
        in_memory_session_factory, age=config.JOB_REAPER_GRACE + timedelta(seconds=30)
    )
    asked = _fake_arq(monkeypatch, {})

    assert await worker.reap_orphaned_jobs(_CTX) == 1

    assert asked == [arq_job_id(old.id)]
    assert await _status_of(in_memory_session_factory, fresh.id) == "pending"
    assert await _status_of(in_memory_session_factory, old.id) == "error"


@pytest.mark.anyio
async def test_reaper_passes_an_aware_cutoff_of_now_minus_the_grace(
    in_memory_session_factory, monkeypatch
):
    query = AsyncMock(return_value=[])
    monkeypatch.setattr(worker, "query_pending_jobs", query)

    before = datetime.now(UTC)
    await worker.reap_orphaned_jobs(_CTX, grace=timedelta(minutes=7))
    after = datetime.now(UTC)

    cutoff = query.await_args.kwargs["created_before"]
    # SQLite drops timezones, so only this check sees a naive cutoff
    assert cutoff.utcoffset() == timedelta(0)
    assert before <= cutoff + timedelta(minutes=7) <= after


def test_reaper_grace_is_short_enough_to_keep_stuck_jobs_retryable():
    # a job that was never queued can't be retried until it is reaped
    assert timedelta(seconds=30) <= config.JOB_REAPER_GRACE <= timedelta(minutes=10)


def test_worker_settings_schedule_the_reaper_at_startup():
    reapers = [
        c
        for c in worker.WorkerSettings.cron_jobs
        if c.coroutine is worker.reap_orphaned_jobs
    ]
    assert len(reapers) == 1
    assert reapers[0].run_at_startup is True


def test_worker_settings_keep_no_arq_results():
    # a stored result blocks re-enqueueing the same _job_id, silently breaking retry
    assert worker.WorkerSettings.keep_result == 0


def test_time_budget_is_ordered_so_the_inner_deadline_fires_first():
    # one specialist call, then at most one frontier call
    slowest_run = config.SPECIALIST_TIMEOUT_S + config.FRONTIER_TIMEOUT_S
    assert slowest_run < config.EXTRACTION_DEADLINE_S
    assert config.EXTRACTION_DEADLINE_S < slowest_run + config.FRONTIER_TIMEOUT_S
    assert config.JOB_TIMEOUT_S > config.EXTRACTION_DEADLINE_S
    assert worker.WorkerSettings.job_timeout == config.JOB_TIMEOUT_S


async def _hangs(**_kwargs):
    await asyncio.sleep(10)


@pytest.mark.anyio
async def test_process_job_deadline_marks_retrying_with_a_non_blank_error(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    monkeypatch.setattr(worker, "run_extraction", _hangs)
    monkeypatch.setattr(worker, "EXTRACTION_DEADLINE_S", 0.05)

    with pytest.raises(Retry):
        await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "retrying"
    assert updated.error == "TimeoutError"


@pytest.mark.anyio
async def test_process_job_deadline_on_last_try_marks_error(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    monkeypatch.setattr(worker, "run_extraction", _hangs)
    monkeypatch.setattr(worker, "EXTRACTION_DEADLINE_S", 0.05)

    await worker.process_job(
        _job_ctx(worker.WorkerSettings.max_tries), job.id, job.file_key
    )

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "error"
    assert updated.error == "TimeoutError"


@pytest.mark.parametrize(
    "exc, expected",
    [
        (TimeoutError(), "TimeoutError"),
        (ValueError("bad input"), "ValueError: bad input"),
    ],
)
def test_describe_error_never_returns_a_blank_message(exc, expected):
    assert worker._describe_error(exc) == expected


async def _with_extractions(factory, job, *, final: bool) -> None:
    # what a completed run persisted before its status write was lost
    rows = [
        Extraction(
            job_id=job.id,
            extractor="specialist",
            model="m",
            trigger="initial",
            parse_error="invalid_output: not json",
        ),
        Extraction(
            job_id=job.id,
            extractor="frontier",
            model="m",
            trigger="parse_fallback",
            invoice_data=None if not final else {"grand_total": "10.00"},
            parse_error=None if final else "rejected_input: 400",
            is_final=final,
        ),
    ]
    async with factory() as session:
        await write_extractions(session, job.id, rows)


async def _extraction_count(factory, job_id: int) -> int:
    async with factory() as session:
        result = await session.exec(
            select(Extraction).where(Extraction.job_id == job_id)
        )
        return len(result.all())


@pytest.mark.anyio
async def test_rerun_of_an_extracted_job_completes_without_extracting_again(
    in_memory_session_factory, monkeypatch
):
    job = await _job_with_status(in_memory_session_factory, "retrying", attempts=1)
    await _with_extractions(in_memory_session_factory, job, final=True)
    fake_run = AsyncMock()
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker.process_job(_job_ctx(2), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    fake_run.assert_not_awaited()
    assert updated.status == "complete"
    # the final row has no parse_error: joining it would crash and turn the job into an error
    assert updated.error is None
    assert updated.attempts == 2
    assert await _extraction_count(in_memory_session_factory, job.id) == 2


@pytest.mark.anyio
async def test_rerun_of_a_total_failure_restores_extraction_failed_with_its_errors(
    in_memory_session_factory, monkeypatch
):
    job = await _job_with_status(in_memory_session_factory, "retrying", attempts=1)
    await _with_extractions(in_memory_session_factory, job, final=False)
    fake_run = AsyncMock()
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker.process_job(_job_ctx(2), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    fake_run.assert_not_awaited()
    # same job state the lost status write would have produced
    assert updated.status == "extraction_failed"
    assert updated.error == "invalid_output: not json; rejected_input: 400"
    assert await _extraction_count(in_memory_session_factory, job.id) == 2


@pytest.mark.anyio
async def test_job_without_extractions_still_runs_extraction(
    in_memory_session_factory, monkeypatch
):
    job = await _make_job(in_memory_session_factory)
    fake_run = AsyncMock(return_value=ExtractionResult(status="complete"))
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    fake_run.assert_awaited_once()


@pytest.mark.anyio
async def test_another_jobs_extractions_do_not_skip_this_job(
    in_memory_session_factory, monkeypatch
):
    other = await _make_job(in_memory_session_factory, "other.png")
    await _with_extractions(in_memory_session_factory, other, final=True)
    job = await _make_job(in_memory_session_factory)
    fake_run = AsyncMock(return_value=ExtractionResult(status="complete"))
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    fake_run.assert_awaited_once()


@pytest.mark.anyio
async def test_lost_status_write_recovers_through_reap_and_retry_without_a_second_run(
    in_memory_session_factory, monkeypatch
):
    # rows persisted, status never updated -> reaped -> retried by hand
    job = await _make_job(in_memory_session_factory)
    await _with_extractions(in_memory_session_factory, job, final=True)
    _fake_arq(monkeypatch, {})
    assert await worker.reap_orphaned_jobs(_CTX) == 1

    async with in_memory_session_factory() as session:
        await retry_job(job_id=job.id, session=session, pool=AsyncMock())
    fake_run = AsyncMock()
    monkeypatch.setattr(worker, "run_extraction", fake_run)
    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    fake_run.assert_not_awaited()
    assert updated.status == "complete"
    assert updated.error is None
    assert await _extraction_count(in_memory_session_factory, job.id) == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc", _STORAGE_RETRYABLE.values(), ids=_STORAGE_RETRYABLE.keys()
)
async def test_process_job_retries_when_storage_is_briefly_unreachable(
    in_memory_session_factory, monkeypatch, stored_image, exc
):
    job = await _make_job(in_memory_session_factory)
    stored_image.side_effect = exc
    fake_run = AsyncMock()
    monkeypatch.setattr(worker, "run_extraction", fake_run)

    with pytest.raises(Retry):
        await worker.process_job(_job_ctx(1), job.id, job.file_key)

    fake_run.assert_not_awaited()
    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "retrying"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc", _STORAGE_NOT_RETRYABLE.values(), ids=_STORAGE_NOT_RETRYABLE.keys()
)
async def test_process_job_fails_fast_when_the_image_object_is_missing(
    in_memory_session_factory, monkeypatch, stored_image, exc
):
    # retrying can't bring a missing object back: fail visibly on the first try
    job = await _make_job(in_memory_session_factory)
    stored_image.side_effect = exc
    monkeypatch.setattr(worker, "run_extraction", AsyncMock())

    await worker.process_job(_job_ctx(1), job.id, job.file_key)

    async with in_memory_session_factory() as session:
        updated = await query_job(session, job.id)
    assert updated.status == "error"
    assert "NoSuchKey" in updated.error


class _FakeClientContext:
    # what build_s3_client returns: entering it yields the client, exiting closes it
    def __init__(self):
        self.client = object()
        self.closed = False

    async def __aenter__(self):
        return self.client

    async def __aexit__(self, *exc):
        self.closed = True


@pytest.mark.anyio
async def test_startup_opens_one_client_and_shutdown_closes_it(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    # distinct values, or a mix-up between the two endpoints would go unnoticed
    monkeypatch.setattr(config, "S3_ENDPOINT_URL", "http://rustfs:9000")
    monkeypatch.setattr(config, "S3_PUBLIC_ENDPOINT_URL", "http://localhost:9000")
    contexts, endpoints = [], []

    def _build(session, *, endpoint_url):
        endpoints.append(endpoint_url)
        contexts.append(_FakeClientContext())
        return contexts[-1]

    monkeypatch.setattr(worker, "build_s3_client", _build)
    ctx = {}

    await worker.startup(ctx)

    assert ctx["s3_client"] is contexts[0].client
    # the worker talks to storage from inside the network, never via the public URL
    assert endpoints == ["http://rustfs:9000"]
    assert contexts[0].closed is False

    await worker.shutdown(ctx)

    assert contexts[0].closed is True


@pytest.mark.anyio
async def test_startup_refuses_to_boot_without_a_bucket(monkeypatch):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setattr(worker, "build_s3_client", lambda *a, **k: _FakeClientContext())

    with pytest.raises(RuntimeError, match="S3_BUCKET"):
        await worker.startup({})


class _FakeLangfuse:
    def __init__(self, error: Exception | None = None):
        self.shutdowns = 0
        self._error = error

    def shutdown(self):
        self.shutdowns += 1
        if self._error is not None:
            raise self._error


@pytest.mark.anyio
async def test_langfuse_shuts_down_on_worker_shutdown_not_startup(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setattr(worker, "build_s3_client", lambda *a, **k: _FakeClientContext())
    langfuse = _FakeLangfuse()
    monkeypatch.setattr(worker, "get_client", lambda: langfuse)
    ctx = {}

    await worker.startup(ctx)

    # a shutdown here would silently stop tracing for the worker's whole life
    assert langfuse.shutdowns == 0

    await worker.shutdown(ctx)

    assert langfuse.shutdowns == 1


@pytest.mark.anyio
async def test_s3_client_still_closes_when_langfuse_shutdown_fails(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    s3 = _FakeClientContext()
    monkeypatch.setattr(worker, "build_s3_client", lambda *a, **k: s3)
    failing = _FakeLangfuse(error=RuntimeError("export failed"))
    monkeypatch.setattr(worker, "get_client", lambda: failing)
    ctx = {}
    await worker.startup(ctx)

    # both are on one exit stack, so one failing close can't skip the other
    with pytest.raises(RuntimeError, match="export failed"):
        await worker.shutdown(ctx)

    assert s3.closed is True


def test_worker_settings_register_the_lifecycle_hooks_not_as_jobs():
    # hooks listed in `functions` would never run at startup
    assert worker.WorkerSettings.on_startup is worker.startup
    assert worker.WorkerSettings.on_shutdown is worker.shutdown
    assert worker.WorkerSettings.functions == [worker.process_job]


def _listing(monkeypatch, *batches: set[str]) -> dict:
    # the bucket's old uploads, one set per page; records what the cleanup asked for
    seen = {}

    async def fake_list(s3_client, cutoff):
        seen["s3_client"] = s3_client
        seen["cutoff"] = cutoff
        for batch in batches:
            yield set(batch)

    monkeypatch.setattr(worker, "list_uploads_s3", fake_list)
    return seen


@pytest.fixture
def deleted(monkeypatch):
    # returns the keys that failed to delete; none by default
    delete = AsyncMock(return_value=[])
    monkeypatch.setattr(worker, "delete_uploads_s3", delete)
    return delete


def _deleted_keys(delete: AsyncMock) -> set[str]:
    return {key for call in delete.await_args_list for key in call.args[1]}


@pytest.mark.anyio
async def test_cleanup_deletes_only_uploads_no_job_points_at(
    in_memory_session_factory, monkeypatch, deleted
):
    await _make_job(in_memory_session_factory, "uploads/has-a-job.png")
    _listing(
        monkeypatch,
        {"uploads/has-a-job.png", "uploads/orphan-1.png", "uploads/orphan-2.png"},
    )

    count = await worker.cleanup_orphaned_uploads({"s3_client": _S3})

    # an old object that still has a job is a live image, not clutter
    assert _deleted_keys(deleted) == {"uploads/orphan-1.png", "uploads/orphan-2.png"}
    assert count == 2


@pytest.mark.anyio
async def test_cleanup_keeps_images_of_failed_jobs(
    in_memory_session_factory, monkeypatch, deleted
):
    # an errored job can be retried, and the retry needs its image
    job = await _make_job(in_memory_session_factory, "uploads/failed.png")
    async with in_memory_session_factory() as session:
        await update_job(session, job.id, "error", 3, "boom")
    _listing(monkeypatch, {"uploads/failed.png"})

    assert await worker.cleanup_orphaned_uploads({"s3_client": _S3}) == 0
    assert _deleted_keys(deleted) == set()


@pytest.mark.anyio
async def test_cleanup_counts_orphans_across_every_batch(
    in_memory_session_factory, monkeypatch, deleted
):
    await _make_job(in_memory_session_factory, "uploads/kept.png")
    _listing(
        monkeypatch,
        {"uploads/o1.png", "uploads/kept.png"},
        {"uploads/o2.png", "uploads/o3.png"},
    )

    count = await worker.cleanup_orphaned_uploads({"s3_client": _S3})

    assert count == 3
    assert _deleted_keys(deleted) == {
        "uploads/o1.png",
        "uploads/o2.png",
        "uploads/o3.png",
    }


@pytest.mark.anyio
async def test_cleanup_with_nothing_old_deletes_nothing_and_still_reports(
    in_memory_session_factory, monkeypatch, deleted, caplog
):
    _listing(monkeypatch)

    with caplog.at_level(logging.INFO, logger=worker.logger.name):
        count = await worker.cleanup_orphaned_uploads({"s3_client": _S3})

    assert count == 0
    deleted.assert_not_awaited()
    # a quiet run still leaves a line proving the cron fired
    assert "Total successful S3 Object deletions: 0" in caplog.text


@pytest.mark.anyio
async def test_cleanup_counts_failed_deletes_separately_across_batches(
    in_memory_session_factory, monkeypatch, deleted, caplog
):
    _listing(monkeypatch, {"uploads/o1.png", "uploads/o2.png"}, {"uploads/o3.png"})
    deleted.side_effect = lambda _client, keys: [
        k for k in keys if k == "uploads/o1.png"
    ]

    with caplog.at_level(logging.INFO, logger=worker.logger.name):
        count = await worker.cleanup_orphaned_uploads({"s3_client": _S3})

    assert count == 2
    assert "Total successful S3 Object deletions: 2" in caplog.text
    assert "Total failed S3 Object deletions: 1" in caplog.text


@pytest.mark.anyio
async def test_cleanup_releases_the_db_session_before_deleting(
    in_memory_session_factory, monkeypatch, deleted
):
    # a slow S3 request must not hold a pooled connection
    _listing(monkeypatch, {"uploads/orphan.png"})
    open_sessions = []

    class _Tracked:
        async def __aenter__(self):
            self.session = in_memory_session_factory()
            open_sessions.append(self)
            return self.session

        async def __aexit__(self, *exc):
            open_sessions.remove(self)
            await self.session.close()

    async def delete(_client, _keys):
        assert open_sessions == []
        return []

    monkeypatch.setattr(worker, "session_factory", _Tracked)
    deleted.side_effect = delete

    assert await worker.cleanup_orphaned_uploads({"s3_client": _S3}) == 1


@pytest.mark.anyio
async def test_startup_configures_logging(monkeypatch):
    # arq only configures its own logger: without this, our INFO lines are dropped
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setattr(worker, "build_s3_client", lambda *a, **k: _FakeClientContext())
    calls = []
    monkeypatch.setattr(worker, "setup_logging", lambda: calls.append(1))
    ctx = {}

    await worker.startup(ctx)
    await worker.shutdown(ctx)

    assert calls == [1]


@pytest.mark.anyio
async def test_cleanup_lists_and_deletes_with_the_worker_client(
    in_memory_session_factory, monkeypatch, deleted
):
    seen = _listing(monkeypatch, {"uploads/orphan.png"})

    await worker.cleanup_orphaned_uploads({"s3_client": _S3})

    assert seen["s3_client"] is _S3
    deleted.assert_awaited_once_with(_S3, ["uploads/orphan.png"])


@pytest.mark.anyio
async def test_cleanup_cutoff_is_now_minus_the_configured_grace(
    in_memory_session_factory, monkeypatch, deleted
):
    seen = _listing(monkeypatch)

    before = datetime.now(UTC)
    await worker.cleanup_orphaned_uploads({"s3_client": _S3})
    after = datetime.now(UTC)

    grace = config.ORPHAN_UPLOAD_GRACE
    assert before - grace <= seen["cutoff"] <= after - grace
    # S3's LastModified is timezone-aware; a naive cutoff raises TypeError on compare
    assert seen["cutoff"].tzinfo is not None


def test_orphan_grace_outlasts_an_upload_request():
    # anything shorter risks deleting an image whose job row is about to commit
    assert config.ORPHAN_UPLOAD_GRACE >= timedelta(minutes=10)


def test_worker_settings_schedule_the_upload_cleanup_but_not_at_startup():
    cleanups = [
        c
        for c in worker.WorkerSettings.cron_jobs
        if c.coroutine is worker.cleanup_orphaned_uploads
    ]
    assert len(cleanups) == 1
    # a delete pass on every worker restart is not what a nightly job is for
    assert cleanups[0].run_at_startup is False
