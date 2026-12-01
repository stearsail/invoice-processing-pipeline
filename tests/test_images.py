import base64
import io
from pathlib import Path
import pytest
from PIL import Image, UnidentifiedImageError
from invoice_pipeline.workflow.images import encode_image_b64


def test_small_image_is_returned_unmodified(tmp_path: Path):
    path = tmp_path / "small.png"
    Image.new("RGB", (500, 500), color="red").save(path, format="PNG")

    result, mime_type = encode_image_b64(path.read_bytes(), max_pixels=1_000_000)

    assert base64.b64decode(result) == path.read_bytes()
    assert mime_type == "image/png"


def test_image_exactly_at_limit_is_not_resized(tmp_path: Path):
    path = tmp_path / "exact.png"
    Image.new("RGB", (1000, 1000), color="green").save(path, format="PNG")

    result, mime_type = encode_image_b64(path.read_bytes(), max_pixels=1_000_000)

    assert base64.b64decode(result) == path.read_bytes()
    assert mime_type == "image/png"


def test_large_image_is_resized_to_fit(tmp_path: Path):
    path = tmp_path / "large.png"
    Image.new("RGB", (2000, 1000), color="blue").save(path, format="PNG")

    result, mime_type = encode_image_b64(path.read_bytes(), max_pixels=1_000_000)

    decoded = base64.b64decode(result)
    resized = Image.open(io.BytesIO(decoded))
    width, height = resized.size

    assert width * height <= 1_000_000
    assert abs((width / height) - 2.0) < 0.01
    assert mime_type == "image/png"


def test_original_jpeg_format_is_preserved_when_not_resized(tmp_path: Path):
    # Regression guard: extractors derive the API-declared MIME type from this
    # return value, not from the file extension — it must reflect the image's
    # real sniffed format (PIL's img.format), or a provider that validates
    # bytes-vs-declared-type (Anthropic) will reject the request.
    path = tmp_path / "small.jpg"
    Image.new("RGB", (500, 500), color="red").save(path, format="JPEG")

    _, mime_type = encode_image_b64(path.read_bytes(), max_pixels=1_000_000)

    assert mime_type == "image/jpeg"


def test_bytes_that_are_not_an_image_raise():
    # the worker categorizes this as bad_input, so the job falls back instead of erroring
    with pytest.raises(UnidentifiedImageError):
        encode_image_b64(b"definitely not an image")
