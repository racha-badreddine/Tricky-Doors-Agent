"""Read dimensions from supported screenshot formats without changing the frame."""

from __future__ import annotations

from io import BytesIO
from numbers import Integral
from pathlib import Path
from struct import unpack_from
from zlib import crc32

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(data: bytes) -> tuple[int, int] | None:
    """Check PNG chunk structure and CRCs, without decompressing image pixels."""
    if not data.startswith(_PNG_SIGNATURE):
        return None
    offset = len(_PNG_SIGNATURE)
    size = None
    has_image_data = False
    while offset + 12 <= len(data):
        length, kind = unpack_from(">I4s", data, offset)
        end = offset + 8 + length
        if end + 4 > len(data):
            return None
        checksum, = unpack_from(">I", data, end)
        if crc32(memoryview(data)[offset + 4:end]) != checksum:
            return None
        if size is None:
            if kind != b"IHDR" or length != 13:
                return None
            w, h, depth, color, compression, filtering, interlace = unpack_from(">IIBBBBB", data, offset + 8)
            depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
            if (not (0 < w < 2**31 and 0 < h < 2**31) or depth not in depths.get(color, ())
                    or compression or filtering or interlace not in (0, 1)):
                return None
            size = (w, h)
        elif kind == b"IHDR":
            return None
        elif kind == b"IDAT":
            has_image_data = has_image_data or length > 0
        elif kind == b"IEND":
            return size if has_image_data and length == 0 and end + 4 == len(data) else None
        offset = end + 4
    return None


def frame_size(frame: object) -> tuple[int, int] | None:
    """Return (width, height), or None for an unreadable or unsupported frame."""
    if isinstance(frame, Path):
        try:
            return frame_size(frame.read_bytes())
        except OSError:
            return None
    if isinstance(frame, bytes):
        if frame.startswith(_PNG_SIGNATURE):
            return png_size(frame)
        return _image_file_size(BytesIO(frame))
    shape = getattr(frame, "shape", ())
    if isinstance(shape, tuple) and len(shape) in (2, 3):
        return _dimensions(shape[1], shape[0])
    size = getattr(frame, "size", None)
    if isinstance(size, tuple) and len(size) == 2:
        return _dimensions(*size)
    return None


def _dimensions(w: object, h: object) -> tuple[int, int] | None:
    if any(isinstance(n, bool) for n in (w, h)):
        return None
    if isinstance(w, Integral) and isinstance(h, Integral) and w > 0 and h > 0:
        return int(w), int(h)
    return None


def _image_file_size(file: BytesIO) -> tuple[int, int] | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(file) as image:
            image.load()
            return image.size
    except (OSError, Image.DecompressionBombError):
        return None
