from contextlib import AbstractAsyncContextManager

import aioboto3
from fastapi import Request
from botocore.config import Config as BotoConfig
from types_aiobotocore_s3 import S3Client


async def get_s3_client(request: Request) -> S3Client:
    return request.app.state.s3


async def get_s3_signer(request: Request) -> S3Client:
    return request.app.state.s3_signer


# returns the client's context manager: enter it (e.g. in an AsyncExitStack) to get the S3Client
def build_s3_client(
    session: aioboto3.Session, *, endpoint_url: str | None
) -> AbstractAsyncContextManager[S3Client]:
    client = session.client(
        "s3",
        endpoint_url=endpoint_url,
        config=BotoConfig(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            connect_timeout=5,
            read_timeout=30,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )
    return client
