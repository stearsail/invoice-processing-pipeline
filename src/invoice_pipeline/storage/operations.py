import asyncio
from collections.abc import AsyncIterator
from datetime import datetime
import logging
from fastapi import UploadFile
from types_aiobotocore_s3 import S3Client
from invoice_pipeline import config
from botocore.exceptions import (
    ClientError,
    EndpointConnectionError,
    ConnectTimeoutError,
    ReadTimeoutError,
)

logger = logging.getLogger(__name__)


async def is_storage_reachable(timeout: float, s3_client: S3Client) -> bool:
    try:
        async with asyncio.timeout(timeout):
            await s3_client.head_bucket(Bucket=config.get_s3_bucket())
        return True
    except (
        ClientError,
        EndpointConnectionError,
        ConnectTimeoutError,
        ReadTimeoutError,
        TimeoutError,
    ) as e:
        logger.warning("S3 health check failed: %r", e)
        return False


async def save_upload_s3(
    s3_client: S3Client, file: UploadFile, key: str, content_type: str
) -> None:
    await file.seek(0)
    data = await file.read()
    await s3_client.put_object(
        Bucket=config.get_s3_bucket(), Key=key, Body=data, ContentType=content_type
    )


async def delete_uploads_s3(s3_client: S3Client, keys: list[str]) -> list[str]:
    if not keys:
        return []
    objects = {"Objects": [{"Key": key} for key in keys]}
    responses = await s3_client.delete_objects(
        Bucket=config.get_s3_bucket(), Delete=objects
    )
    for deleted in responses.get("Deleted", []):
        logger.info("Deleted S3 object (key: %s)", deleted["Key"])
    for error in responses.get("Errors", []):
        logger.warning(
            "Failed deletion for S3 object (KEY: %s, CODE %s: %s)",
            error["Key"],
            error.get("Code"),
            error.get("Message"),
        )
    return [error["Key"] for error in responses.get("Errors", [])]


async def get_upload_s3(s3_client: S3Client, key: str) -> bytes:
    response = await s3_client.get_object(Bucket=config.get_s3_bucket(), Key=key)
    async with response["Body"] as stream:
        data = await stream.read()
    return data


async def create_presigned_url(
    s3_signer: S3Client, key: str, expires_in: int = config.IMAGE_URL_EXPIRES_S
) -> str:
    url = await s3_signer.generate_presigned_url(
        "get_object",
        Params={"Bucket": config.get_s3_bucket(), "Key": key},
        ExpiresIn=expires_in,
    )
    return url


async def list_uploads_s3(
    s3_client: S3Client, cutoff: datetime
) -> AsyncIterator[set[str]]:
    paginator = s3_client.get_paginator("list_objects_v2")
    operation_parameters = {"Bucket": config.get_s3_bucket(), "Prefix": "uploads/"}
    page_iterator = paginator.paginate(**operation_parameters)
    async for page in page_iterator:
        keys = set()
        for obj in page.get("Contents", []):
            if obj["LastModified"] < cutoff:
                keys.add(obj["Key"])
        if keys:
            yield keys
