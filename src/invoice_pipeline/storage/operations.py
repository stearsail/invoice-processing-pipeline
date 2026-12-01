import asyncio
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
