"""Взгляд и доля времени, когда он на объекте или на линии.

Координаты не читаются из картинки ролика. generate пишет синтетический
файл «имя.gaze.csv»: каждый седьмой кадр взгляд уходит к верхнему краю поля,
на остальных он стоит на объекте с небольшим сдвигом. capture записывает
в тот же формат точки с веб-камеры или айтрекера.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from object_concentration.detect import FrameHit

# Допуск вокруг прямоугольника объекта, в пикселях.
# 32 px покрывает ближние промахи записанного тестового ряда и не захватывает взгляды далеко от полоски.
_BOX_MARGIN = 32


@dataclass(frozen=True)
class GazeScore:
    frames: int
    on_object: int
    on_line: int
    joint: int
    degree_object: float
    degree_line: float
    degree_joint: float
    rmse_to_object_px: float | None


def gaze_for_points(
    field: tuple[int, int, int, int],
    points: list[tuple[int, int, int]],
) -> list[tuple[int, int]]:
    """Точка взгляда (x, y) на каждый кадр траектории объекта"""
    if not points:
        raise ValueError("Нет кадров для взгляда")
    left, top, right, bottom = field
    gazes: list[tuple[int, int]] = []
    for index, (center_x, center_y, _offset) in enumerate(points):
        if index % 7 == 0:
            gaze_x = center_x
            gaze_y = top + 12
        else:
            gaze_x = center_x + ((index % 5) - 2) * 4
            gaze_y = center_y + ((index % 3) - 1) * 3
        gaze_x = min(max(gaze_x, left), right - 1)
        gaze_y = min(max(gaze_y, top), bottom - 1)
        gazes.append((int(gaze_x), int(gaze_y)))
    return gazes


def gaze_path_for(video_path: str | Path) -> Path:
    return Path(video_path).with_suffix(".gaze.csv")


def write_gaze(path: str | Path, gazes: list[tuple[int, int]]) -> None:
    file_path = Path(path)
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "x", "y"])
        for index, (x_value, y_value) in enumerate(gazes):
            writer.writerow([index, int(x_value), int(y_value)])


def read_gaze(path: str | Path) -> list[tuple[int, int]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Файл взгляда не найден: {file_path}")
    gazes: list[tuple[int, int]] = []
    with file_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "x" not in reader.fieldnames or "y" not in reader.fieldnames:
            raise ValueError("В файле взгляда нужны столбцы x и y")
        for row in reader:
            gazes.append((int(row["x"]), int(row["y"])))
    if not gazes:
        raise ValueError("В файле взгляда нет кадров")
    return gazes


def score_gaze(
    hits: list[FrameHit],
    gazes: list[tuple[int, int]],
    target_y: float,
    line_spacing_px: float,
) -> GazeScore:
    if not hits:
        raise ValueError("В видео нет кадров")
    if len(gazes) != len(hits):
        raise ValueError(
            f"Взгляд задан для {len(gazes)} кадров, в видео их {len(hits)}"
        )
    if line_spacing_px <= 0:
        raise ValueError("Шаг линий должен быть положительным")

    half = line_spacing_px / 2.0
    on_object = 0
    on_line = 0
    joint = 0
    squares: list[float] = []
    for hit, (gaze_x, gaze_y) in zip(hits, gazes):
        gaze_on_bar = hit.object_box is not None and _inside(gaze_x, gaze_y, hit.object_box)
        object_on_line = hit.object_y is not None and abs(hit.object_y - target_y) <= half
        if abs(gaze_y - target_y) <= half:
            on_line += 1
        if gaze_on_bar:
            on_object += 1
        if object_on_line and gaze_on_bar:
            joint += 1
        if hit.object_x is not None and hit.object_y is not None:
            squares.append((gaze_x - hit.object_x) ** 2 + (gaze_y - hit.object_y) ** 2)

    frames = len(hits)
    rmse = math.sqrt(sum(squares) / len(squares)) if squares else None
    return GazeScore(
        frames=frames,
        on_object=on_object,
        on_line=on_line,
        joint=joint,
        degree_object=on_object / frames,
        degree_line=on_line / frames,
        degree_joint=joint / frames,
        rmse_to_object_px=rmse,
    )


def format_gaze_report(result: GazeScore) -> str:
    lines = [
        f"Взгляд на объекте: {result.on_object} из {result.frames}",
        f"Доля взгляда на объекте: {result.degree_object:.3f} ({result.degree_object * 100:.1f}%)",
        f"Взгляд на целевой линии: {result.on_line} из {result.frames}",
        f"Доля взгляда на линии: {result.degree_line:.3f} ({result.degree_line * 100:.1f}%)",
        (
            f"Степень концентрации со взглядом C_joint: {result.degree_joint:.3f} "
            f"({result.joint} из {result.frames})"
        ),
    ]
    if result.rmse_to_object_px is None:
        lines.append("RMSE взгляда до объекта: нет")
    else:
        lines.append(f"RMSE взгляда до объекта: {result.rmse_to_object_px:.2f} px")
    lines.append(
        "C_joint — доля кадров, где объект на целевой линии и взгляд в этот же кадр внутри объекта "
        "или в допуске 32 px вокруг него."
    )
    return "\n".join(lines)


def _inside(gaze_x: int, gaze_y: int, box: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = box
    return (x0 - _BOX_MARGIN) <= gaze_x < (x1 + _BOX_MARGIN) and (y0 - _BOX_MARGIN) <= gaze_y < (
        y1 + _BOX_MARGIN
    )
