import io
import logging
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import aioboto3

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image
from botocore.exceptions import EndpointConnectionError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import OutOfMemoryError as RedisOutOfMemoryError
from redis.exceptions import TimeoutError as RedisTimeoutError
from sqlalchemy.exc import OperationalError
from starlette.datastructures import Headers
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from invoice_pipeline import config
from invoice_pipeline.api.routers import extraction
from invoice_pipeline.api.schema.responses import RejectedFile
from invoice_pipeline.db.models import Job
from invoice_pipeline.db.operations import create_jobs
from invoice_pipeline.queue.jobs import arq_job_id
from invoice_pipeline.storage.client import build_s3_client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def in_memory_session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _image(fmt: str = "PNG") -> bytes:
    # random noise: every call yields distinct bytes, and a PNG large enough to truncate
    buf = io.BytesIO()
    Image.effect_noise((64, 64), 64).convert("RGB").save(buf, format=fmt)
    return buf.getvalue()


def _upload_file(
    name: str,
    data: bytes | None = None,
    content_type: str = "image/png",
    size: int | None = None,
) -> UploadFile:
    payload = _image() if data is None else data
    # Starlette always sets size on real requests; mirror that so tests take the same path
    return UploadFile(
        file=io.BytesIO(payload),
        filename=name,
        size=len(payload) if size is None else size,
        headers=Headers({"content-type": content_type}),
    )


class _FakeS3:
    # records what the real put_object would store, keyed by object key
    def __init__(self, fail_on_put: int | None = None):
        self.objects: dict[str, dict] = {}
        self._fail_on_put = fail_on_put

    async def put_object(self, *, Bucket, Key, Body, ContentType):
        if len(self.objects) + 1 == self._fail_on_put:
            raise EndpointConnectionError(endpoint_url="http://rustfs:9000")
        self.objects[Key] = {
            "bucket": Bucket,
            "body": Body,
            "content_type": ContentType,
        }


@pytest.fixture
def bucket(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    return _FakeS3()


async def _upload(factory, files, pool=None, s3=None):
    async with factory() as session:
        return await extraction.upload(
            files=files,
            s3_client=s3 or _FakeS3(),
            session=session,
            pool=pool or AsyncMock(),
        )


async def _job_rows(factory) -> list[Job]:
    async with factory() as session:
        return (await session.exec(select(Job))).all()


@pytest.mark.anyio
async def test_upload_creates_and_enqueues_a_job_per_valid_file(
    in_memory_session_factory, bucket
):
    pool = AsyncMock()
    files = [
        _upload_file("a.png"),
        _upload_file("b.jpg", _image("JPEG"), "image/jpeg"),
        _upload_file("c.png"),
    ]

    response = await _upload(in_memory_session_factory, files, pool)

    assert [j.status for j in response.jobs] == ["pending"] * 3
    assert response.rejected == []
    enqueued = [call.args[1] for call in pool.enqueue_job.await_args_list]
    assert enqueued == [j.job_id for j in response.jobs]


@pytest.mark.anyio
async def test_upload_stores_the_whole_file_under_its_detected_format(
    in_memory_session_factory, bucket
):
    # labelled PNG, actually a JPEG: the bytes decide the extension and Content-Type
    jpeg = _image("JPEG")

    response = await _upload(
        in_memory_session_factory,
        [_upload_file("scan.png", jpeg, "image/png")],
        s3=bucket,
    )

    [job] = await _job_rows(in_memory_session_factory)
    assert job.id == response.jobs[0].job_id
    assert job.file_key.startswith("uploads/")
    assert job.file_key.endswith(".jpeg")
    stored = bucket.objects[job.file_key]
    assert stored["bucket"] == "test-bucket"
    # a wrong Content-Type makes the browser download the image instead of showing it
    assert stored["content_type"] == "image/jpeg"
    # the checks read the file to the end; the save must rewind and send every byte
    assert stored["body"] == jpeg


@pytest.mark.anyio
async def test_upload_gives_every_file_its_own_key(in_memory_session_factory, bucket):
    # a PUT to an existing key silently overwrites: keys must never collide
    files = [_upload_file("invoice.png"), _upload_file("invoice.png")]

    response = await _upload(in_memory_session_factory, files, s3=bucket)

    assert len(response.jobs) == 2
    assert len(bucket.objects) == 2


@pytest.mark.anyio
async def test_upload_accepts_a_real_png_with_a_generic_content_type(
    in_memory_session_factory, bucket
):
    files = [_upload_file("scan", content_type="application/octet-stream")]

    response = await _upload(in_memory_session_factory, files)

    assert len(response.jobs) == 1
    [job] = await _job_rows(in_memory_session_factory)
    assert job.file_key.endswith(".png")


_PNG = _image()

_BAD_FILES = {
    "empty": ("empty.png", b"", "image/png", None),
    "too_large": ("huge.png", _PNG, "image/png", extraction._MAX_UPLOAD_BYTES + 1),
    "type_mismatch": ("evil.png", b"MZ" + b"\0" * 200, "image/png", None),
    "unsupported_type": (
        "doc.pdf",
        b"%PDF-1.7\n" + b"\0" * 200,
        "application/pdf",
        None,
    ),
    "unreadable_image": ("cut.png", _PNG[: len(_PNG) // 2], "image/png", None),
}


@pytest.mark.anyio
@pytest.mark.parametrize("reason", list(_BAD_FILES))
async def test_upload_rejects_a_bad_file_and_still_processes_the_rest(
    in_memory_session_factory, bucket, reason
):
    name, data, content_type, size = _BAD_FILES[reason]
    pool = AsyncMock()
    files = [_upload_file("good.png"), _upload_file(name, data, content_type, size)]

    response = await _upload(in_memory_session_factory, files, pool, s3=bucket)

    assert len(response.jobs) == 1
    assert response.rejected == [
        RejectedFile(filename=name, content_type=content_type, reason=reason)
    ]
    # the rejected file is never saved, given a job row, or queued
    assert len(bucket.objects) == 1
    assert len(await _job_rows(in_memory_session_factory)) == 1
    assert pool.enqueue_job.await_count == 1


@pytest.mark.anyio
async def test_upload_checks_size_before_content(in_memory_session_factory, bucket):
    # an empty PDF is reported as empty, not as an unsupported type
    files = [_upload_file("good.png"), _upload_file("x.pdf", b"", "application/pdf")]

    response = await _upload(in_memory_session_factory, files)

    assert [r.reason for r in response.rejected] == ["empty"]


@pytest.mark.anyio
async def test_upload_keeps_the_first_copy_of_a_duplicate(
    in_memory_session_factory, bucket
):
    same = _image()
    files = [
        _upload_file("first.png", same),
        _upload_file("other.png"),
        _upload_file("copy.png", same),
    ]

    response = await _upload(in_memory_session_factory, files)

    assert len(response.jobs) == 2
    assert [(r.filename, r.reason) for r in response.rejected] == [
        ("copy.png", "duplicate_in_batch")
    ]


@pytest.mark.anyio
async def test_upload_with_every_file_rejected_is_422_with_grouped_reasons(
    in_memory_session_factory, bucket
):
    pool = AsyncMock()
    files = [
        _upload_file("a.pdf", b"%PDF-1.7\n" + b"\0" * 50, "application/pdf"),
        _upload_file("b.pdf", b"%PDF-1.7\n" + b"\1" * 50, "application/pdf"),
        _upload_file("c.png", b"", "image/png"),
    ]

    with pytest.raises(HTTPException) as exc_info:
        await _upload(in_memory_session_factory, files, pool, s3=bucket)

    assert exc_info.value.status_code == 422
    assert "3" in exc_info.value.detail
    assert "2 unsupported_type" in exc_info.value.detail
    assert "1 empty" in exc_info.value.detail
    assert bucket.objects == {}
    assert await _job_rows(in_memory_session_factory) == []
    pool.enqueue_job.assert_not_awaited()


@pytest.mark.anyio
async def test_upload_passes_the_derived_arq_id_as_arqs_job_id(
    in_memory_session_factory, bucket
):
    pool = AsyncMock()

    response = await _upload(in_memory_session_factory, [_upload_file("a.png")], pool)

    [job] = response.jobs
    call = pool.enqueue_job.await_args
    # positional args go to process_job: the DB id must stay an int
    assert call.args[1] == job.job_id
    assert call.kwargs["_job_id"] == arq_job_id(job.job_id)


@pytest.mark.anyio
async def test_upload_logs_and_still_responds_when_arq_already_has_the_job(
    in_memory_session_factory, bucket, caplog
):
    pool = AsyncMock()
    pool.enqueue_job.return_value = None

    with caplog.at_level(logging.WARNING, logger=extraction.__name__):
        response = await _upload(
            in_memory_session_factory, [_upload_file("a.png")], pool
        )

    [job] = response.jobs
    assert job.status == "pending"
    assert arq_job_id(job.job_id) in caplog.text


@pytest.mark.parametrize(
    "data, expected", [(b"", "empty"), (b"x" * 10, None)], ids=["empty", "small"]
)
def test_check_size_measures_a_file_without_a_declared_size(data, expected):
    file = UploadFile(file=io.BytesIO(data), filename="f.png", size=None)

    assert extraction._check_size(file) == expected
    assert file.file.tell() == 0


# --- GET /extraction/image/{job_id}: redirect to a presigned URL ---------------


@pytest.fixture
async def signer(monkeypatch):
    # a real client: presigning is local, so nothing is ever sent to this endpoint
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    session = aioboto3.Session(
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        region_name="us-east-1",
    )
    async with build_s3_client(session, endpoint_url="http://localhost:9000") as client:
        yield client


async def _stored_job(factory, key: str = "uploads/abc.png") -> Job:
    async with factory() as session:
        [job] = await create_jobs(session, [key])
        return job


@pytest.mark.anyio
async def test_image_redirects_temporarily_to_a_presigned_url_for_the_jobs_key(
    in_memory_session_factory, signer
):
    job = await _stored_job(in_memory_session_factory)

    async with in_memory_session_factory() as session:
        response = await extraction.get_job_image(
            job_id=job.id, session=session, s3_signer=signer
        )

    # 307, never 301/308: a cached permanent redirect would outlive the URL's expiry
    assert response.status_code == 307
    url = urlsplit(response.headers["location"])
    params = parse_qs(url.query)
    # signed for the address the browser can reach, path-style: /bucket/key
    assert f"{url.scheme}://{url.netloc}" == "http://localhost:9000"
    assert url.path == "/test-bucket/uploads/abc.png"
    assert params["X-Amz-Algorithm"] == ["AWS4-HMAC-SHA256"]
    assert params["X-Amz-Expires"] == [str(config.IMAGE_URL_EXPIRES_S)]
    # the host is part of the signature: why the signer uses the public endpoint
    assert params["X-Amz-SignedHeaders"] == ["host"]


@pytest.mark.anyio
async def test_image_for_an_unknown_job_is_a_404(in_memory_session_factory, signer):
    async with in_memory_session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await extraction.get_job_image(
                job_id=999, session=session, s3_signer=signer
            )

    assert exc_info.value.status_code == 404


def _db_down() -> OperationalError:
    return OperationalError("INSERT INTO job", {}, Exception("connection refused"))


async def _upload_three(factory, pool, s3):
    files = [_upload_file(f"{n}.png") for n in "abc"]
    return await _upload(factory, files, pool, s3)


@pytest.mark.anyio
async def test_storage_failure_mid_batch_creates_and_enqueues_nothing(
    in_memory_session_factory, bucket
):
    # an error must mean no file got through, so uploading again is safe
    pool = AsyncMock()

    with pytest.raises(EndpointConnectionError):
        await _upload_three(in_memory_session_factory, pool, _FakeS3(fail_on_put=3))

    assert await _job_rows(in_memory_session_factory) == []
    pool.enqueue_job.assert_not_awaited()


@pytest.mark.anyio
async def test_failed_insert_enqueues_nothing_and_leaves_images_to_the_cron(
    in_memory_session_factory, bucket, monkeypatch
):
    monkeypatch.setattr(extraction, "create_jobs", AsyncMock(side_effect=_db_down()))
    pool = AsyncMock()

    with pytest.raises(OperationalError):
        await _upload_three(in_memory_session_factory, pool, bucket)

    pool.enqueue_job.assert_not_awaited()
    # the commit may have landed despite the error: deleting here could lose live images
    assert len(bucket.objects) == 3


@pytest.mark.anyio
async def test_batch_is_committed_before_anything_is_enqueued(
    in_memory_session_factory, bucket
):
    # a worker that picks a job up before its row exists would fail it
    visible = []

    async def enqueue(*_args, **_kwargs):
        visible.append(len(await _job_rows(in_memory_session_factory)))

    pool = AsyncMock()
    pool.enqueue_job.side_effect = enqueue

    await _upload_three(in_memory_session_factory, pool, bucket)

    assert visible == [3, 3, 3]


@pytest.mark.parametrize(
    "exc", [RedisConnectionError, RedisTimeoutError, RedisOutOfMemoryError]
)
@pytest.mark.anyio
async def test_failed_enqueue_still_reports_every_committed_job(
    in_memory_session_factory, bucket, caplog, exc
):
    # failing the request here would make the client upload the batch again
    pool = AsyncMock()
    pool.enqueue_job.side_effect = [AsyncMock(), exc("redis"), AsyncMock()]

    with caplog.at_level(logging.WARNING, logger=extraction.__name__):
        response = await _upload_three(in_memory_session_factory, pool, bucket)

    rows = await _job_rows(in_memory_session_factory)
    assert [j.job_id for j in response.jobs] == [r.id for r in rows]
    assert len(rows) == 3
    # one failure must not stop the rest
    assert pool.enqueue_job.await_count == 3
    assert f"Job {response.jobs[1].job_id} was created but not enqueued" in caplog.text


@pytest.mark.anyio
async def test_a_bug_while_enqueueing_is_not_swallowed(
    in_memory_session_factory, bucket
):
    pool = AsyncMock()
    pool.enqueue_job.side_effect = TypeError("bad argument")

    with pytest.raises(TypeError):
        await _upload_three(in_memory_session_factory, pool, bucket)


@pytest.mark.anyio
async def test_upload_accepts_exactly_the_maximum_number_of_files(
    in_memory_session_factory, bucket, monkeypatch
):
    monkeypatch.setattr(extraction, "_MAX_UPLOAD_FILES", 3)

    response = await _upload_three(in_memory_session_factory, AsyncMock(), bucket)

    assert len(response.jobs) == 3


@pytest.mark.anyio
async def test_upload_over_the_file_limit_is_refused_before_any_work(
    in_memory_session_factory, bucket, monkeypatch
):
    monkeypatch.setattr(extraction, "_MAX_UPLOAD_FILES", 2)
    hashing = AsyncMock(return_value=[])
    monkeypatch.setattr(extraction, "_find_batch_duplicates", hashing)
    pool = AsyncMock()

    with pytest.raises(HTTPException) as exc_info:
        await _upload_three(in_memory_session_factory, pool, bucket)

    assert exc_info.value.status_code == 422
    # the frontend only displays a string detail; it must name both numbers
    assert isinstance(exc_info.value.detail, str)
    assert "3" in exc_info.value.detail
    assert "maximum 2" in exc_info.value.detail
    hashing.assert_not_awaited()
    assert bucket.objects == {}
    assert await _job_rows(in_memory_session_factory) == []
    pool.enqueue_job.assert_not_awaited()


def test_upload_limits_match_the_frontend():
    page = config.PROJECT_ROOT / "frontend" / "src" / "pages" / "UploadPage.jsx"
    source = page.read_text()
    megabytes = extraction._MAX_UPLOAD_BYTES // (1024 * 1024)

    assert f"const MAX_UPLOAD_FILES = {extraction._MAX_UPLOAD_FILES}\n" in source
    assert f"const MAX_UPLOAD_BYTES = {megabytes} * 1024 * 1024\n" in source
