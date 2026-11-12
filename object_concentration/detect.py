"""Поиск объекта и направляющих линий на кадре задачи"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from object_concentration.metric import Concentration, summarize

# Доля ширины кадра. Линия пересекает почти всё поле, объект короче
_LINE_WIDTH_FRACTION = 0.60
_OBJECT_MAX_FRACTION = 0.55
_OBJECT_MIN_WIDTH = 12
_OBJECT_MIN_ROWS = 4
# Сколько пустых строк можно перепрыгнуть, если линию закрыл объект
_OBJECT_ROW_GAP = 2


@dataclass(frozen=True)
class FrameHit:
    line_ys: tuple[float, ...]
    object_y: float | None
    object_x: float | None
    # x0, y0, x1, y1; правый и нижний края не входят в прямоугольник
    object_box: tuple[int, int, int, int] | None = None


def ink_mask(frame: np.ndarray) -> np.ndarray:
    red = frame[:, :, 0].astype(np.int16)
    green = frame[:, :, 1].astype(np.int16)
    blue = frame[:, :, 2].astype(np.int16)
    dark = red + green + blue < 420
    blueish = (blue > red + 20) & (blue + 10 > green)
    return dark & blueish & (red < 140)


def detect_frame(frame: np.ndarray) -> FrameHit:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Кадр должен быть цветным изображением H×W×3")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    mask = ink_mask(frame)
    height, width = mask.shape
    row_count = mask.sum(axis=1)
    line_limit = _LINE_WIDTH_FRACTION * width
    is_line = row_count >= line_limit
    line_ys = _line_centers(is_line)

    min_width = max(_OBJECT_MIN_WIDTH, int(0.02 * width))
    max_width = int(_OBJECT_MAX_FRACTION * width)
    segments: list[tuple[int, int, int]] = []
    for y in range(height):
        if is_line[y]:
            continue
        run = _longest_run(mask[y], min_width, max_width)
        if run is None:
            continue
        x0, x1 = run
        segments.append((y, x0, x1))

    object_x, object_y, object_box = _object_center(segments, frame, is_line)
    return FrameHit(line_ys=line_ys, object_y=object_y, object_x=object_x, object_box=object_box)


def measure_frames(frames: list[np.ndarray], target: str = "middle") -> Concentration:
    if not frames:
        raise ValueError("В видео нет кадров")
    hits = [detect_frame(frame) for frame in frames]
    line_sets = [hit.line_ys for hit in hits if len(hit.line_ys) >= 2]
    if not line_sets:
        raise ValueError("На кадрах не найдены направляющие линии")

    counts: dict[int, int] = {}
    for lines in line_sets:
        counts[len(lines)] = counts.get(len(lines), 0) + 1
    line_count = max(counts, key=lambda count: (counts[count], count))
    chosen = [lines for lines in line_sets if len(lines) == line_count]
    stacked = np.median(np.asarray(chosen, dtype=np.float64), axis=0)
    centers = tuple(float(value) for value in stacked)
    spacing = float(np.median(np.diff(stacked)))
    target_index = _target_index(len(centers), target)
    target_y = centers[target_index]

    errors: list[float | None] = []
    for hit in hits:
        if hit.object_y is None:
            errors.append(None)
        else:
            errors.append(float(hit.object_y) - target_y)
    return summarize(errors, spacing, target_y, target_index, len(centers))


def _target_index(line_count: int, target: str) -> int:
    if target == "middle":
        return line_count // 2
    try:
        index = int(target)
    except ValueError as exc:
        raise ValueError("Номер линии: middle или целое с нуля") from exc
    if index < 0 or index >= line_count:
        raise ValueError(f"Номер линии {index} вне диапазона 0..{line_count - 1}")
    return index


def _line_centers(is_line: np.ndarray) -> tuple[float, ...]:
    centers: list[float] = []
    y = 0
    height = len(is_line)
    while y < height:
        if not is_line[y]:
            y += 1
            continue
        start = y
        while y < height and is_line[y]:
            y += 1
        centers.append((start + y - 1) / 2.0)
    return tuple(centers)


def _longest_run(row: np.ndarray, min_width: int, max_width: int) -> tuple[int, int] | None:
    bits = row.astype(np.int16, copy=False)
    padded = np.diff(np.concatenate(([np.int16(0)], bits, [np.int16(0)])))
    starts = np.flatnonzero(padded == 1)
    ends = np.flatnonzero(padded == -1)
    best: tuple[int, int] | None = None
    best_len = 0
    for x0, x1 in zip(starts, ends):
        length = int(x1 - x0)
        if length < min_width or length > max_width:
            continue
        if length > best_len:
            best = (int(x0), int(x1))
            best_len = length
    return best


def _object_center(
    segments: list[tuple[int, int, int]],
    frame: np.ndarray,
    is_line: np.ndarray,
) -> tuple[float | None, float | None, tuple[int, int, int, int] | None]:
    if not segments:
        return None, None, None
    groups: list[list[tuple[int, int, int]]] = []
    current = [segments[0]]
    for segment in segments[1:]:
        if segment[0] - current[-1][0] <= _OBJECT_ROW_GAP + 1:
            current.append(segment)
        else:
            groups.append(current)
            current = [segment]
    groups.append(current)

    def weight(group: list[tuple[int, int, int]]) -> int:
        return sum(x1 - x0 for _y, x0, x1 in group)

    group = max(groups, key=weight)
    if len(group) < _OBJECT_MIN_ROWS:
        return None, None, None
    group = _restore_bar_rows_on_lines(group, frame, is_line)
    y_values = np.concatenate(
        [np.full(x1 - x0, y, dtype=np.float64) for y, x0, x1 in group]
    )
    x_values = np.concatenate(
        [np.arange(x0, x1, dtype=np.float64) for _y, x0, x1 in group]
    )
    box = (
        int(min(item[1] for item in group)),
        int(min(item[0] for item in group)),
        int(max(item[2] for item in group)),
        int(max(item[0] for item in group)) + 1,
    )
    return float(np.median(x_values)), float(np.median(y_values)), box


def _restore_bar_rows_on_lines(
    group: list[tuple[int, int, int]],
    frame: np.ndarray,
    is_line: np.ndarray,
) -> list[tuple[int, int, int]]:
    x0 = int(np.median([item[1] for item in group]))
    x1 = int(np.median([item[2] for item in group]))
    present = {item[0] for item in group}
    first = group[0][0]
    last = group[-1][0]
    height = frame.shape[0]
    restored = list(group)
    y_from = max(0, first - _OBJECT_ROW_GAP)
    y_to = min(height, last + _OBJECT_ROW_GAP + 1)
    for y in range(y_from, y_to):
        if y in present or not bool(is_line[y]):
            continue
        if _bar_covers_line(frame[y], x0, x1):
            restored.append((y, x0, x1))
    restored.sort()
    return restored


def _bar_covers_line(row: np.ndarray, x0: int, x1: int) -> bool:
    if x1 - x0 < 4:
        return False
    inside = row[x0:x1].astype(np.int16).sum(axis=1)
    left = row[max(0, x0 - 30) : max(0, x0 - 2)]
    right = row[min(row.shape[0], x1 + 2) : min(row.shape[0], x1 + 30)]
    parts = [part for part in (left, right) if len(part)]
    if not parts or inside.size < 4:
        return False
    outside = np.concatenate(parts).astype(np.int16).sum(axis=1)
    if outside.size < 5:
        return False
    return float(inside.mean()) + 25 < float(outside.mean())
