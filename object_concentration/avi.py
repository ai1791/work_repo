from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

class UnsupportedAvi(ValueError):
    """AVI есть, но это не несжатый 24-битный ролик."""


def _chunk(tag: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 else b""
    return tag + struct.pack("<I", len(payload)) + payload + pad


def _list(kind: bytes, payload: bytes) -> bytes:
    return _chunk(b"LIST", kind + payload)


def write_avi(path: str | Path, frames: list[np.ndarray], fps: int) -> None:
    if fps <= 0:
        raise ValueError("Частота кадров должна быть положительной")
    if not frames:
        raise ValueError("Нет кадров для записи")
    first = frames[0]
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Кадр должен быть массивом H×W×3")
    height, width = first.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError("Пустой кадр")
    stride = ((width * 3 + 3) // 4) * 4
    frame_bytes = stride * height

    encoded: list[bytes] = []
    for index, frame in enumerate(frames):
        if frame.shape != first.shape:
            raise ValueError(f"Кадр {index} имеет размер {frame.shape}, ожидался {first.shape}")
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        raw = bytearray(frame_bytes)
        for row in range(height):
            bgr = frame[height - 1 - row, :, ::-1].astype(np.uint8, copy=False)
            start = row * stride
            raw[start : start + width * 3] = bgr.tobytes()
        encoded.append(bytes(raw))

    usec = int(round(1_000_000 / fps))
    avih = struct.pack(
        "<14I",
        usec,
        frame_bytes * fps,
        0,
        0x10,
        len(encoded),
        0,
        1,
        frame_bytes,
        width,
        height,
        0,
        0,
        0,
        0,
    )
    strh = struct.pack(
        "<4s4sIHHIIIIIIIIhhhh",
        b"vids",
        b"DIB ",
        0,
        0,
        0,
        0,
        1,
        fps,
        0,
        len(encoded),
        frame_bytes,
        0xFFFFFFFF,
        frame_bytes,
        0,
        0,
        width,
        height,
    )
    strf = struct.pack(
        "<IiiHHIIiiII",
        40,
        width,
        height,
        1,
        24,
        0,
        frame_bytes,
        0,
        0,
        0,
        0,
    )
    hdrl = _list(
        b"hdrl",
        _chunk(b"avih", avih) + _list(b"strl", _chunk(b"strh", strh) + _chunk(b"strf", strf)),
    )

    movi_body = bytearray()
    index = bytearray()
    cursor = 4
    for blob in encoded:
        block = _chunk(b"00db", blob)
        movi_body += block
        index += struct.pack("<4sIII", b"00db", 0x10, cursor, len(blob))
        cursor += len(block)
    movi = _list(b"movi", bytes(movi_body))
    body = b"AVI " + hdrl + movi + _chunk(b"idx1", bytes(index))
    data = b"RIFF" + struct.pack("<I", len(body)) + body
    Path(path).write_bytes(data)


def _iter_chunks(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        tag = data[pos : pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        payload_at = pos + 8
        payload_end = payload_at + size
        if payload_end > len(data):
            raise ValueError("AVI обрезан")
        yield tag, data[payload_at:payload_end]
        pos = payload_end + (size & 1)


def read_avi_fps(path: str | Path) -> float | None:
    """Частота кадров несжатого AVI этой программы. Для других файлов — None."""
    file_path = Path(path)
    with file_path.open("rb") as handle:
        header = handle.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"AVI ":
            return None
        # avih стоит в начале hdrl, далеко в кадры не заглядываем
        chunk = handle.read(8192)
    marker = chunk.find(b"avih")
    if marker < 0 or marker + 12 > len(chunk):
        return None
    usec = struct.unpack_from("<I", chunk, marker + 8)[0]
    if usec <= 0:
        return None
    return 1_000_000 / usec


def read_avi(path: str | Path) -> list[np.ndarray]:
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"AVI ":
        raise ValueError("Файл не является несжатым AVI этой программы")
    declared = struct.unpack_from("<I", data, 4)[0]
    end = min(len(data), 8 + declared)
    width = height = None
    frames: list[bytes] = []
    for tag, payload in _iter_chunks(data, 12, end):
        if tag != b"LIST" or len(payload) < 4:
            continue
        kind = payload[:4]
        if kind == b"hdrl":
            width, height = _video_size(payload[4:])
        elif kind == b"movi":
            for ctag, blob in _iter_chunks(payload, 4, len(payload)):
                if ctag in (b"00db", b"00dc"):
                    frames.append(blob)
    if width is None or height is None:
        raise ValueError("В AVI нет заголовка видео")
    if not frames:
        raise ValueError("В видео нет кадров")
    stride = ((width * 3 + 3) // 4) * 4
    expected = stride * height
    images: list[np.ndarray] = []
    for blob in frames:
        if len(blob) < expected:
            raise ValueError("Кадр AVI короче заявленного размера")
        image = np.empty((height, width, 3), dtype=np.uint8)
        for row in range(height):
            src = row * stride
            bgr = np.frombuffer(blob[src : src + width * 3], dtype=np.uint8).reshape(width, 3)
            image[height - 1 - row, :, 0] = bgr[:, 2]
            image[height - 1 - row, :, 1] = bgr[:, 1]
            image[height - 1 - row, :, 2] = bgr[:, 0]
        images.append(image)
    return images


def _video_size(hdrl_payload: bytes) -> tuple[int, int]:
    found: tuple[int, int] | None = None
    for tag, payload in _iter_chunks(hdrl_payload, 0, len(hdrl_payload)):
        if tag != b"LIST" or payload[:4] != b"strl":
            continue
        for stag, spayload in _iter_chunks(payload, 4, len(payload)):
            if stag != b"strf" or len(spayload) < 20:
                continue
            _bi_size, width, height, _planes, bit_count, compression = struct.unpack_from(
                "<IiiHHI", spayload, 0
            )
            if compression != 0 or bit_count != 24:
                raise UnsupportedAvi("Ожидается несжатый AVI с 24 битами на пиксель")
            found = (int(width), abs(int(height)))
    if found is None:
        raise ValueError("В AVI не найден размер кадра")
    return found
