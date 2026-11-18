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
from object_concentration.features import EyeSample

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


# write_gaze и read_gaze по-прежнему только frame,x,y. Лишние столбцы read_gaze не читает.
def read_eye_table(path: str | Path, fps: float) -> list[EyeSample]:
    """Столбцы x,y обязательны. frame если есть, иначе номер строки с нуля.
    t = frame / fps. Опционально pupil, openness, blink (1/0/пусто -> True/False/None).
    Нет столбца — поле None. Пустой файл и fps<=0 — ValueError на русском, в стиле существующих сообщений gaze.py.
    valid = конечные x и y."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Частота кадров должна быть положительной")
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Файл взгляда не найден: {file_path}")
    samples: list[EyeSample] = []
    with file_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("В файле взгляда нет кадров")
        if "x" not in reader.fieldnames or "y" not in reader.fieldnames:
            raise ValueError("В файле взгляда нужны столбцы x и y")
        has_frame = "frame" in reader.fieldnames
        has_pupil = "pupil" in reader.fieldnames
        has_open = "openness" in reader.fieldnames
        has_blink = "blink" in reader.fieldnames
        for index, row in enumerate(reader):
            if has_frame:
                frame_value = _optional_float(row.get("frame"), "frame")
                frame = float(index) if frame_value is None else frame_value
            else:
                frame = float(index)
            x_value = _optional_float(row.get("x"), "x")
            y_value = _optional_float(row.get("y"), "y")
            pupil = _optional_float(row.get("pupil"), "pupil") if has_pupil else None
            openness = _optional_float(row.get("openness"), "openness") if has_open else None
            blink = _optional_blink(row.get("blink")) if has_blink else None
            samples.append(
                EyeSample(
                    t=frame / fps,
                    x=x_value,
                    y=y_value,
                    valid=x_value is not None and y_value is not None,
                    openness=openness,
                    pupil=pupil,
                    blink=blink,
                )
            )
    if not samples:
        raise ValueError("В файле взгляда нет кадров")
    return samples


def write_eye_table(path: str | Path, samples: list[EyeSample], fps: float) -> None:
    """Столбцы frame,x,y,pupil,openness,blink. frame = round(t * fps).
    None пишется пустой клеткой. blink True/False -> 1/0."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Частота кадров должна быть положительной")
    file_path = Path(path)
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "x", "y", "pupil", "openness", "blink"])
        for sample in samples:
            if sample.blink is None:
                blink_cell = ""
            else:
                blink_cell = "1" if sample.blink else "0"
            writer.writerow(
                [
                    int(round(sample.t * fps)),
                    _cell_text(sample.x),
                    _cell_text(sample.y),
                    _cell_text(sample.pupil),
                    _cell_text(sample.openness),
                    blink_cell,
                ]
            )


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


def _cell_text(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    number = float(value)
    rounded = round(number)
    if abs(number - rounded) <= 1e-9:
        return str(int(rounded))
    return repr(number)


def _optional_float(cell: str | None, label: str) -> float | None:
    if cell is None:
        return None
    text = cell.strip()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"В файле взгляда нечисловое значение столбца {label}") from exc
    if not math.isfinite(value):
        return None
    return value


def _optional_blink(cell: str | None) -> bool | None:
    if cell is None:
        return None
    text = cell.strip()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError("В файле взгляда столбец blink должен быть 1, 0 или пустым") from exc
    if value == 1.0:
        return True
    if value == 0.0:
        return False
    raise ValueError("В файле взгляда столбец blink должен быть 1, 0 или пустым")
