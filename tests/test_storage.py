import asyncio
import io
import logging
import socket
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta

import aioboto3
import pytest
from botocore.exceptions import ClientError
from fastapi import UploadFile
from moto.server import ThreadedMotoServer

from invoice_pipeline import config
from invoice_pipeline.storage.client import build_s3_client
from invoice_pipeline.storage.operations import (
    create_presigned_url,
    delete_uploads_s3,
    get_upload_s3,
    is_storage_reachable,
    list_uploads_s3,
    save_upload_s3,
)

_BUCKET = "test-bucket"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def moto_endpoint():
    # moto's in-process mocks don't intercept aiobotocore, so run its HTTP server
    port = _free_port()
    server = ThreadedMotoServer(port=port, verbose=False)
    server.start()
    yield f"http://127.0.0.1:{port}"
    server.stop()


def _session() -> aioboto3.Session:
    return aioboto3.Session(
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        region_name="us-east-1",
    )


@pytest.fixture
async def s3(moto_endpoint, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", _BUCKET)
    async with build_s3_client(_session(), endpoint_url=moto_endpoint) as client:
        try:
            await client.create_bucket(Bucket=_BUCKET)
        except client.exceptions.BucketAlreadyOwnedByYou:
            pass
        yield client


def _consumed_upload(data: bytes) -> UploadFile:
    # the upload checks read every file to its end before it is saved
    upload = UploadFile(file=io.BytesIO(data), filename="a.png")
    upload.file.read()
    return upload


@pytest.mark.anyio
async def test_save_then_get_round_trips_the_exact_bytes(s3):
    data = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 50

    await save_upload_s3(s3, _consumed_upload(data), "uploads/a.png", "image/png")

    assert await get_upload_s3(s3, "uploads/a.png") == data


@pytest.mark.anyio
async def test_save_rewinds_an_already_read_upload(s3):
    # without the rewind, an exhausted file uploads as a silent zero-byte object
    await save_upload_s3(s3, _consumed_upload(b"payload"), "uploads/b.png", "image/png")

    head = await s3.head_object(Bucket=_BUCKET, Key="uploads/b.png")
    assert head["ContentLength"] == len(b"payload")


@pytest.mark.anyio
async def test_save_stores_the_content_type_the_browser_will_receive(s3):
    await save_upload_s3(s3, _consumed_upload(b"jpeg"), "uploads/c.jpeg", "image/jpeg")

    head = await s3.head_object(Bucket=_BUCKET, Key="uploads/c.jpeg")
    assert head["ContentType"] == "image/jpeg"


@pytest.mark.anyio
async def test_get_of_a_missing_key_raises_no_such_key(s3):
    with pytest.raises(ClientError) as exc_info:
        await get_upload_s3(s3, "uploads/never-uploaded.png")

    assert exc_info.value.response["Error"]["Code"] == "NoSuchKey"


@pytest.mark.anyio
async def test_storage_is_reachable_when_the_bucket_exists(s3):
    assert await is_storage_reachable(2, s3_client=s3) is True


@pytest.mark.anyio
async def test_storage_is_not_ready_when_the_bucket_is_missing(s3, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "bucket-that-was-never-created")

    assert await is_storage_reachable(2, s3_client=s3) is False


@pytest.mark.anyio
async def test_storage_is_not_reachable_when_nothing_listens(monkeypatch, caplog):
    monkeypatch.setenv("S3_BUCKET", _BUCKET)
    dead = f"http://127.0.0.1:{_free_port()}"
    async with build_s3_client(_session(), endpoint_url=dead) as client:
        assert await is_storage_reachable(2, s3_client=client) is False

    assert "S3 health check failed" in caplog.text


@pytest.mark.anyio
async def test_presigned_url_is_sigv4_path_style_and_expires(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", _BUCKET)
    async with build_s3_client(
        _session(), endpoint_url="http://localhost:9000"
    ) as signer:
        url = await create_presigned_url(signer, "uploads/a.png", expires_in=120)

    assert url.startswith("http://localhost:9000/test-bucket/uploads/a.png?")
    # botocore defaults to legacy SigV2 query auth here; s3v4 must stay configured
    assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in url
    assert "AWSAccessKeyId=" not in url
    assert "X-Amz-Expires=120" in url


@pytest.mark.anyio
async def test_presigned_url_fetches_the_object(s3, moto_endpoint):
    await s3.put_object(
        Bucket=_BUCKET, Key="uploads/d.png", Body=b"img", ContentType="image/png"
    )
    url = await create_presigned_url(s3, "uploads/d.png")

    with urllib.request.urlopen(url) as response:
        assert response.read() == b"img"
        assert response.headers["Content-Type"] == "image/png"


def test_build_s3_client_uses_path_style_sigv4_and_short_timeouts():
    async def inspect():
        async with build_s3_client(
            _session(), endpoint_url="http://rustfs:9000"
        ) as client:
            return client.meta.config, client.meta.endpoint_url

    client_config, endpoint = asyncio.run(inspect())

    assert endpoint == "http://rustfs:9000"
    assert client_config.s3["addressing_style"] == "path"
    assert client_config.signature_version == "s3v4"
    # botocore's 60s defaults would hang an upload for a minute on an outage
    assert client_config.connect_timeout <= 10
    assert client_config.read_timeout <= 60


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_get_s3_bucket_refuses_a_missing_or_empty_bucket(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("S3_BUCKET", raising=False)
    else:
        monkeypatch.setenv("S3_BUCKET", value)

    with pytest.raises(RuntimeError, match="S3_BUCKET"):
        config.get_s3_bucket()


def test_get_s3_bucket_returns_the_configured_name(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "invoice-pipeline-dev")

    assert config.get_s3_bucket() == "invoice-pipeline-dev"


@pytest.mark.anyio
async def test_batch_delete_removes_only_the_given_objects(s3):
    for key in ("uploads/e1.png", "uploads/e2.png", "uploads/keep.png"):
        await s3.put_object(Bucket=_BUCKET, Key=key, Body=b"img")

    failed = await delete_uploads_s3(s3, ["uploads/e1.png", "uploads/e2.png"])

    assert failed == []
    assert await get_upload_s3(s3, "uploads/keep.png") == b"img"
    for key in ("uploads/e1.png", "uploads/e2.png"):
        with pytest.raises(ClientError):
            await s3.head_object(Bucket=_BUCKET, Key=key)


@pytest.mark.anyio
async def test_batch_delete_of_a_missing_key_is_not_a_failure(s3):
    # S3 deletes are idempotent: a rerun must not fail on an already-gone key
    assert await delete_uploads_s3(s3, ["uploads/never-uploaded.png"]) == []


@pytest.mark.anyio
async def test_batch_delete_of_nothing_sends_no_request(s3):
    # S3 rejects an empty batch as MalformedXML; most nightly runs have no orphans
    assert await delete_uploads_s3(s3, []) == []


class _PartlyFailingS3:
    async def delete_objects(self, *, Bucket, Delete):
        # S3 answers 200 even when single deletes fail
        return {
            "Deleted": [{"Key": "uploads/ok.png"}],
            "Errors": [
                {"Key": "uploads/bad.png", "Code": "AccessDenied", "Message": "no"},
                {"Key": "uploads/bare.png"},
            ],
        }


@pytest.mark.anyio
async def test_batch_delete_returns_and_logs_the_keys_that_failed(monkeypatch, caplog):
    monkeypatch.setenv("S3_BUCKET", _BUCKET)

    with caplog.at_level(logging.INFO, logger="invoice_pipeline.storage.operations"):
        failed = await delete_uploads_s3(
            _PartlyFailingS3(),
            ["uploads/ok.png", "uploads/bad.png", "uploads/bare.png"],
        )

    assert failed == ["uploads/bad.png", "uploads/bare.png"]
    # deletes are irreversible: the log is the only record of what was removed
    assert "uploads/ok.png" in caplog.text
    assert "AccessDenied" in caplog.text


@pytest.fixture
async def empty_bucket(s3, monkeypatch):
    # listing tests need a bucket no other test has written to
    name = f"listing-{uuid.uuid4().hex[:12]}"
    await s3.create_bucket(Bucket=name)
    monkeypatch.setenv("S3_BUCKET", name)
    return name


async def _put(s3, bucket: str, *keys: str) -> None:
    await asyncio.gather(
        *(s3.put_object(Bucket=bucket, Key=k, Body=b"img") for k in keys)
    )


async def _batches(s3, cutoff: datetime) -> list[set[str]]:
    return [batch async for batch in list_uploads_s3(s3, cutoff)]


def _future() -> datetime:
    return datetime.now(UTC) + timedelta(minutes=5)


def _past() -> datetime:
    return datetime.now(UTC) - timedelta(minutes=5)


@pytest.mark.anyio
async def test_listing_yields_uploads_older_than_the_cutoff(s3, empty_bucket):
    await _put(s3, empty_bucket, "uploads/a.png", "uploads/b.jpeg")

    assert await _batches(s3, _future()) == [{"uploads/a.png", "uploads/b.jpeg"}]


@pytest.mark.anyio
async def test_listing_skips_objects_newer_than_the_cutoff(s3, empty_bucket):
    # an upload whose job row isn't committed yet must never look like an orphan
    await _put(s3, empty_bucket, "uploads/a.png")

    assert await _batches(s3, _past()) == []


@pytest.mark.anyio
async def test_listing_ignores_objects_outside_uploads(s3, empty_bucket):
    await _put(s3, empty_bucket, "uploads/a.png", "exports/x.jsonl", "uploadsX.png")

    assert await _batches(s3, _future()) == [{"uploads/a.png"}]


@pytest.mark.anyio
async def test_listing_an_empty_bucket_yields_nothing(s3, empty_bucket):
    # S3 omits "Contents" entirely when nothing matches
    assert await _batches(s3, _future()) == []


@pytest.mark.anyio
async def test_listing_walks_every_page_one_batch_per_page(s3, empty_bucket):
    keys = {f"uploads/{i:04}.png" for i in range(1005)}
    await _put(s3, empty_bucket, *keys)

    batches = await _batches(s3, _future())

    # S3 returns at most 1000 keys per page; delete_objects accepts at most 1000
    assert len(batches) == 2
    assert all(len(b) <= 1000 for b in batches)
    assert set().union(*batches) == keys
