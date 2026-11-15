"""Чтение видео: несжатый AVI без зависимостей, остальные форматы через OpenCV."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from object_concentration.avi import UnsupportedAvi, read_avi, read_avi_fps


def video_fps(path: str | Path, default: float = 10.0) -> float:
    """Частота показа: из заголовка AVI, иначе из OpenCV, иначе default."""
    file_path = Path(path)
    found = read_avi_fps(file_path)
    if found is not None and found > 0:
        return found
    try:
        import cv2
    except ImportError:
        return default
    capture = cv2.VideoCapture(str(file_path))
    try:
        if not capture.isOpened():
            return default
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if fps > 1.0:
        return fps
    return default


def read_video(path: str | Path) -> list[np.ndarray]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Видео не найдено: {file_path}")
    if file_path.stat().st_size == 0:
        raise ValueError("Файл видео пуст")

    header = file_path.read_bytes()[:12]
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        try:
            return read_avi(file_path)
        except UnsupportedAvi:
            frames = _read_cv2(file_path)
            if frames is not None:
                return frames
            raise

    frames = _read_cv2(file_path)
    if frames is None:
        raise ValueError(
            "Этот формат читается только при установленном opencv-python. "
            "Для файла без OpenCV нужен несжатый AVI, который пишет команда generate."
        )
    return frames


def _read_cv2(path: Path) -> list[np.ndarray] | None:
    try:
        import cv2
    except ImportError:
        return None
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    frames: list[np.ndarray] = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError("В видео нет кадров")
    return frames
