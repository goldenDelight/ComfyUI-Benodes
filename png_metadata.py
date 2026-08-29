from __future__ import annotations

import zlib
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class BatchPolishError(RuntimeError):
    """Raised when workflow metadata extraction fails."""


def parse_png_text_chunks(path: Path) -> dict[str, str]:
    with path.open("rb") as handle:
        if handle.read(8) != PNG_SIGNATURE:
            raise BatchPolishError(f"{path} is not a PNG file with Comfy metadata")

        chunks: dict[str, str] = {}
        while True:
            length_raw = handle.read(4)
            if len(length_raw) != 4:
                break

            length = int.from_bytes(length_raw, "big")
            chunk_type = handle.read(4)
            chunk_data = handle.read(length)
            handle.read(4)

            if chunk_type == b"IEND":
                break

            if chunk_type == b"tEXt":
                keyword, text = chunk_data.split(b"\x00", 1)
                chunks[decode_png_text(keyword)] = decode_png_text(text)
            elif chunk_type == b"zTXt":
                keyword, remainder = chunk_data.split(b"\x00", 1)
                compressed = remainder[1:]
                text = zlib.decompress(compressed)
                chunks[decode_png_text(keyword)] = decode_png_text(text)
            elif chunk_type == b"iTXt":
                keyword, remainder = chunk_data.split(b"\x00", 1)
                compression_flag = remainder[0]
                remainder = remainder[2:]
                _, remainder = remainder.split(b"\x00", 1)
                _, remainder = remainder.split(b"\x00", 1)
                text = zlib.decompress(remainder) if compression_flag else remainder
                chunks[decode_png_text(keyword)] = decode_png_text(text)

        return chunks


def decode_png_text(data: bytes) -> str:
    for encoding in ("utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")
