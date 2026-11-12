"""Кадры задачи: зелёное поле, горизонтальные линии, движущийся объект"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from object_concentration.avi import write_avi
from object_concentration.gaze import gaze_for_points, gaze_path_for, write_gaze

# Отклонение центра объекта от средней линии, в пикселях образца 960×450.
# Половина шага линий равна 14: 0, 10 и 14 — на линии, 15 и -20 — мимо.
SAMPLE_OFFSETS: tuple[int, ...] = (0,) * 10 + (10,) * 5 + (14,) * 5 + (15,) * 5 + (-20,) * 5


@dataclass(frozen=True)
class Scene:
    width: int = 960
    height: int = 450
    field: tuple[int, int, int, int] = (8, 80, 948, 438)
    line_ys: tuple[int, ...] = (202, 230, 258, 286, 314)
    bar_w: int = 159
    bar_h: int = 17
    line_color: tuple[int, int, int] = (70, 110, 140)
    bar_color: tuple[int, int, int] = (45, 82, 115)

    @property
    def target_y(self) -> int:
        return self.line_ys[len(self.line_ys) // 2]

    @property
    def spacing(self) -> int:
        gaps = [b - a for a, b in zip(self.line_ys, self.line_ys[1:])]
        return int(np.median(gaps))


def render_frame(scene: Scene, center_x: int, center_y: int) -> np.ndarray:
    left, top, right, bottom = scene.field
    image = np.full((scene.height, scene.width, 3), 255, dtype=np.uint8)
    span = bottom - top
    blend = np.linspace(0.0, 1.0, span, dtype=np.float64)[:, None]
    top_color = np.array([180, 211, 165], dtype=np.float64)
    bottom_color = np.array([155, 196, 135], dtype=np.float64)
    column = (top_color * (1.0 - blend) + bottom_color * blend).astype(np.uint8)
    image[top:bottom, left:right] = column.reshape(span, 1, 3)

    border = np.array([120, 160, 115], dtype=np.uint8)
    image[top, left:right] = border
    image[bottom - 1, left:right] = border
    image[top:bottom, left] = border
    image[top:bottom, right - 1] = border

    for line_y in scene.line_ys:
        image[line_y, left + 2 : right - 2] = scene.line_color

    half_w = scene.bar_w // 2
    half_h = scene.bar_h // 2
    y0 = center_y - half_h
    y1 = center_y + half_h + 1
    x0 = center_x - half_w
    x1 = center_x + half_w + 1
    if y0 < top or y1 > bottom or x0 < left or x1 > right:
        raise ValueError("Объект выходит за поле")
    image[y0:y1, x0:x1] = scene.bar_color
    return image


def trajectory(scene: Scene, offsets: tuple[int, ...] = SAMPLE_OFFSETS) -> list[tuple[int, int, int]]:
    """Список (x, y, смещение от целевой линии) по кадрам"""
    left, _top, right, _bottom = scene.field
    half_w = scene.bar_w // 2
    x_start = left + half_w + 8
    x_stop = right - half_w - 9
    xs = np.linspace(x_start, x_stop, len(offsets))
    points: list[tuple[int, int, int]] = []
    for x_value, offset in zip(xs, offsets):
        center_y = scene.target_y + int(offset)
        points.append((int(round(float(x_value))), center_y, int(offset)))
    return points


def render_trajectory(
    scene: Scene | None = None,
    offsets: tuple[int, ...] = SAMPLE_OFFSETS,
) -> tuple[list[np.ndarray], list[tuple[int, int, int]]]:
    scene = scene or Scene()
    points = trajectory(scene, offsets)
    frames = [render_frame(scene, x, y) for x, y, _offset in points]
    return frames, points


def write_png(path: str | Path, frame: np.ndarray) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("PNG пишется из кадра uint8 H×W×3")
    height, width = frame.shape[:2]
    raw = b"".join(b"\x00" + frame[y].tobytes() for y in range(height))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def draw_gaze(frame: np.ndarray, gaze_x: int, gaze_y: int) -> np.ndarray:
    image = frame.copy()
    height, width = image.shape[:2]
    color = np.array([220, 30, 30], dtype=np.uint8)
    for delta in range(-4, 5):
        xx = gaze_x + delta
        yy = gaze_y + delta
        if 0 <= xx < width:
            image[gaze_y, xx] = color
        if 0 <= yy < height:
            image[yy, gaze_x] = color
    return image


def generate_video(
    path: str | Path,
    fps: int = 10,
    scene: Scene | None = None,
    offsets: tuple[int, ...] = SAMPLE_OFFSETS,
    preview_dir: str | Path | None = None,
) -> list[tuple[int, int, int]]:
    scene = scene or Scene()
    frames, points = render_trajectory(scene, offsets)
    gazes = gaze_for_points(scene.field, points)
    write_avi(path, frames, fps)
    write_gaze(gaze_path_for(path), gazes)
    if preview_dir is not None:
        folder = Path(preview_dir)
        folder.mkdir(parents=True, exist_ok=True)
        indexes = sorted({0, len(frames) // 2, len(frames) - 1})
        for index in indexes:
            marked = draw_gaze(frames[index], gazes[index][0], gazes[index][1])
            write_png(folder / f"frame_{index:03d}.png", marked)
    return points
