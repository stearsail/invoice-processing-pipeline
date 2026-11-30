from fastapi import UploadFile
from invoice_pipeline import config


async def save_upload_s3(
    s3_client, file: UploadFile, key: str, content_type: str
) -> None:
    await file.seek(0)
    data = await file.read()
    await s3_client.put_object(
        Bucket=config.S3_BUCKET, Key=key, Body=data, ContentType=content_type
    )


async def get_upload_s3(s3_client, key: str) -> bytes:
    response = await s3_client.get_object(Bucket=config.S3_BUCKET, Key=key)
    async with response["Body"] as stream:
        data = await stream.read()
    return data
