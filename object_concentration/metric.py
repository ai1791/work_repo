"""Степень концентрации объекта на целевой линии.

C — доля кадров, в которых центр объекта ближе к целевой линии, чем к соседней:
    |y - y*| <= d/2,
где d — шаг между направляющими. Кадр без объекта считается промахом.

C_soft учитывает величину отклонения:
    C_soft = d / (d + 2 * RMSE).
RMSE считается только по кадрам, где объект найден.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Concentration:
    frames: int
    missed: int
    on_line: int
    degree: float
    rmse_px: float | None
    mae_px: float | None
    degree_soft: float | None
    line_spacing_px: float
    target_y: float
    target_index: int
    line_count: int
    errors_px: tuple[float | None, ...]

    @property
    def found(self) -> int:
        return self.frames - self.missed


def summarize(
    errors_px: list[float | None],
    line_spacing_px: float,
    target_y: float,
    target_index: int,
    line_count: int,
) -> Concentration:
    if not errors_px:
        raise ValueError("В видео нет кадров")
    if line_spacing_px <= 0:
        raise ValueError("Шаг линий должен быть положительным")
    if line_count < 2:
        raise ValueError("Нужны хотя бы две направляющие линии")

    half = line_spacing_px / 2.0
    on_line = 0
    missed = 0
    squares: list[float] = []
    absolutes: list[float] = []
    for error in errors_px:
        if error is None or math.isnan(error):
            missed += 1
            continue
        if abs(error) <= half:
            on_line += 1
        squares.append(error * error)
        absolutes.append(abs(error))

    degree = on_line / len(errors_px)
    if squares:
        rmse = math.sqrt(sum(squares) / len(squares))
        mae = sum(absolutes) / len(absolutes)
        soft = line_spacing_px / (line_spacing_px + 2.0 * rmse)
    else:
        rmse = mae = soft = None

    return Concentration(
        frames=len(errors_px),
        missed=missed,
        on_line=on_line,
        degree=degree,
        rmse_px=rmse,
        mae_px=mae,
        degree_soft=soft,
        line_spacing_px=line_spacing_px,
        target_y=target_y,
        target_index=target_index,
        line_count=line_count,
        errors_px=tuple(errors_px),
    )


def format_report(result: Concentration) -> str:
    lines = [
        f"Кадров: {result.frames}",
        f"Кадров без объекта: {result.missed}",
        f"Направляющих линий: {result.line_count}",
        (
            f"Целевая линия: {result.target_index + 1}-я из {result.line_count} сверху, "
            f"y={result.target_y:.1f}"
        ),
        f"Шаг линий: {result.line_spacing_px:.2f} px",
        f"Кадров на линии: {result.on_line} из {result.frames}",
        f"Степень концентрации C: {result.degree:.3f} ({result.degree * 100:.1f}%)",
    ]
    if result.rmse_px is None or result.degree_soft is None or result.mae_px is None:
        lines.append("RMSE: нет (объект не найден ни на одном кадре)")
        lines.append("C_soft: нет")
    else:
        lines.append(f"RMSE: {result.rmse_px:.2f} px")
        lines.append(f"MAE: {result.mae_px:.2f} px")
        lines.append(f"C_soft: {result.degree_soft:.3f}")
    lines.append(
        "C — доля кадров, где центр объекта не дальше половины шага линий от целевой. "
        "C_soft = d / (d + 2·RMSE)."
    )
    return "\n".join(lines)
