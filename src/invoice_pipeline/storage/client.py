import aioboto3
from fastapi import Request
from botocore.config import Config as BotoConfig


async def get_s3_client(request: Request):
    return request.app.state.s3


def build_s3_client(session: aioboto3.Session, *, endpoint_url: str | None):
    client = session.client(
        "s3",
        endpoint_url=endpoint_url,
        config=BotoConfig(
            s3={"addressing_style": "path"},
            connect_timeout=5,
            read_timeout=30,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )
    return client
