"""Поле упражнения. Время модели меняется только при вызове step."""

from __future__ import annotations

import math
import random
from functools import lru_cache
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import pygame


# Пиковое ускорение на поле 1000×450, средняя пауза и длительность импульса.
_LEVELS = {
    "easy": (400, 2.6, 0.75),
    "normal": (600, 1.8, 0.8),
    "hard": (850, 1.1, 0.9),
}
_DRAG = 5.0  # с⁻¹
_RED = (227, 28, 28)
_GREEN = (14, 135, 60)
_BLUE = (45, 82, 115)


class Field:
    """Координаты центров в пикселях, ось Y направлена вниз.

    strength задаёт пик ускорения в пикселях/с² (0 отключает возмущения).
    interval — средняя пауза до очередного импульса (разброс ±25%),
    duration — его длительность. Оба времени задаются в секундах.
    """

    def __init__(
        self, width: int, height: int, seed: int, difficulty: str = "normal",
        strength: float | None = None, interval: float | None = None,
        duration: float | None = None,
    ) -> None:
        if width < 100 or height < 50:
            raise ValueError("Минимальный размер поля — 100×50")
        if difficulty not in _LEVELS:
            raise ValueError("Уровень сложности: easy, normal или hard")
        scale = min(width / 1000, height / 450)
        peak, pause, length = _LEVELS[difficulty]
        self.strength = peak * scale if strength is None else strength
        self.interval = pause if interval is None else interval
        self.duration = length if duration is None else duration
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("Сила возмущения должна быть конечной и неотрицательной")
        if not all(math.isfinite(t) and t > 0 for t in (self.interval, self.duration)):
            raise ValueError("Пауза и длительность должны быть конечными и положительными")

        self._size = width, height
        self._spacing = round(30 * scale)
        self._line_width = max(1, round(1.5 * scale))
        self._background = None
        # Чётные размеры позволяют совместить края проёма и полоски без округления.
        self.geometry = {
            "target_x": round(width * 0.31),
            "target_y": height // 2 - self._spacing,
            "gap_width": 2 * round(91 * scale),
            "gap_height": 2 * round(18 * scale),
            "object_width": 2 * round(77 * scale),
            "object_height": 2 * round(8 * scale),
            "bar_height": round(20 * scale),
        }
        self._x = float(self.geometry["target_x"])
        self._y = float(self.geometry["target_y"])
        self._vx = self._vy = 0.0
        self._hand_acceleration = 1150 * scale
        self._speed_limit = 380 * scale
        self._rng = random.Random(seed)
        self._time = 0.0
        self._start = self.interval * self._rng.uniform(0.75, 1.25)
        self._count = self._disturbance_id = 0
        self._ax = self._ay = 0.0

    def _disturbance(self) -> None:
        if self.strength == 0 or self._time <= self._start:
            return
        phase = (self._time - self._start) / self.duration
        if phase >= 1:
            self._start = self._time + self.interval * self._rng.uniform(0.75, 1.25)
            self._disturbance_id = 0
            self._ax = self._ay = 0.0
            return
        if not self._disturbance_id:
            self._count += 1
            self._disturbance_id = self._count
            angle = self._rng.random() * math.tau
            self._direction = math.cos(angle), math.sin(angle)
        # Ускорение и его производная непрерывны на обоих краях импульса.
        magnitude = self.strength * math.sin(math.pi * phase) ** 2
        self._ax = magnitude * self._direction[0]
        self._ay = magnitude * self._direction[1]

    def step(self, dt: float, left: tuple[float, float], right: tuple[float, float]) -> None:
        """Один шаг в секундах (штатно 1/120); векторы рук имеют длину до 1."""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Шаг времени должен быть конечным и неотрицательным")
        if dt == 0:
            return
        lx, ly = left
        rx, ry = right
        self._time += dt
        self._disturbance()

        # Сопротивление пропорционально скорости, притяжения к цели нет.
        decay = math.exp(-_DRAG * dt)
        gain = (1 - decay) / _DRAG
        self._vx = self._vx * decay + ((lx + rx) * self._hand_acceleration + self._ax) * gain
        self._vy = self._vy * decay + ((ly + ry) * self._hand_acceleration + self._ay) * gain
        speed = math.hypot(self._vx, self._vy)
        if speed > self._speed_limit:
            self._vx *= self._speed_limit / speed
            self._vy *= self._speed_limit / speed

        # При касании гасится только нормальная составляющая: можно скользить вдоль края.
        self._x, self._vx = _advance(self._x, self._vx, dt, self._size[0], self.geometry["object_width"])
        self._y, self._vy = _advance(self._y, self._vy, dt, self._size[1], self.geometry["object_height"])

    def _inside(self) -> bool:
        g = self.geometry
        return (
            2 * abs(self._x - g["target_x"]) <= g["gap_width"] - g["object_width"]
            and 2 * abs(self._y - g["target_y"]) <= g["gap_height"] - g["object_height"]
        )

    def snapshot(self, feedback: bool) -> dict[str, float | int | bool]:
        g = self.geometry
        inside = self._inside()
        return {
            "object_x": self._x, "object_y": self._y,
            "target_x": g["target_x"], "target_y": g["target_y"],
            "velocity_x": self._vx, "velocity_y": self._vy,
            "disturbance_x": self._ax, "disturbance_y": self._ay,
            "distance_to_target": math.hypot(self._x - g["target_x"], self._y - g["target_y"]),
            "object_inside": inside, "highlight_active": feedback and inside,
            "disturbance_id": self._disturbance_id,
        }

    def draw(self, surface: pygame.Surface, feedback: bool) -> None:
        """Рисует текущее состояние без смены кадра и без продвижения модели."""
        self.draw_frame(surface, self._x, self._y, feedback and self._inside())

    def draw_frame(self, surface, object_x, object_y, highlight_active):
        """Общая отрисовка текущего поля и сохранённого кадра без пересчёта физики."""
        import pygame

        if surface.get_size() != self._size:
            raise ValueError("Размер поверхности не совпадает с размером поля")
        g = self.geometry
        x, y = g["target_x"], g["target_y"]
        if self._background is None:
            width, height = self._size
            bg = pygame.Surface(self._size)
            top = pygame.Color(180, 211, 165)
            for row in range(height):
                color = top.lerp((155, 196, 135), row / (height - 1))
                pygame.draw.line(bg, color, (0, row), (width - 1, row))
            for i in range(-1, 4):
                line_y = y + i * self._spacing
                pygame.draw.line(bg, (83, 122, 136), (1, line_y), (width - 2, line_y), self._line_width)
            pygame.draw.rect(bg, (120, 160, 115), bg.get_rect(), 1)
            self._background = bg
        surface.blit(self._background, (0, 0))
        color = _GREEN if highlight_active else _RED
        gap_w, gap_h, bar_h = g["gap_width"], g["gap_height"], g["bar_height"]
        for bar_y in (y - gap_h // 2 - bar_h, y + gap_h // 2):
            pygame.draw.rect(surface, color, (x - gap_w // 2, bar_y, gap_w, bar_h))
        obj = pygame.Rect(0, 0, g["object_width"], g["object_height"])
        obj.center = round(object_x), round(object_y)
        pygame.draw.rect(surface, _BLUE, obj)


def _advance(pos: float, velocity: float, dt: float, size: int, extent: int) -> tuple[float, float]:
    pos += velocity * dt
    margin = extent / 2 + 1  # Сохраняем видимой рамку поля.
    if pos <= margin:
        return margin, 0.0
    if pos >= size - margin:
        return size - margin, 0.0
    return pos, velocity


def panel(surface: pygame.Surface, title: str, lines: Sequence[str]) -> None:
    """Экран инструкций или паузы. Перенос строк выполняет pygame-ce."""
    surface.blit(_panel_image(surface.get_size(), title, tuple(lines)), (0, 0))


@lru_cache(maxsize=1)
def _panel_image(size: tuple[int, int], title: str, lines: tuple[str, ...]) -> pygame.Surface:
    import pygame

    if not pygame.font.get_init():
        pygame.font.init()
    width, height = size
    screen = pygame.Surface(size)
    screen.fill((214, 232, 207))
    unit = max(12, round(min(width / 48, height / 28)))
    fonts = "segoeui,dejavusans,liberationsans,arial,notosans"
    heading = pygame.font.SysFont(fonts, round(unit * 1.5), bold=True)
    body = pygame.font.SysFont(fonts, unit)
    text_width = max(8 * unit, min(32 * unit, round(width * 0.88) - 4 * unit))
    header = heading.render(title, True, (19, 75, 59), wraplength=text_width)
    rows = [body.render(line or " ", True, (36, 59, 66), wraplength=text_width) for line in lines]
    spacing = unit // 2
    card_height = 4 * unit + header.get_height() + sum(row.get_height() + spacing for row in rows)
    card = pygame.Rect(0, 0, text_width + 4 * unit, card_height)
    image = pygame.Surface((card.width, card.height + spacing), pygame.SRCALPHA)
    pygame.draw.rect(image, (49, 84, 58, 30), card.move(0, spacing), border_radius=unit)
    pygame.draw.rect(image, (252, 254, 250), card, border_radius=unit)
    image.blit(header, (2 * unit, unit))
    y = 2 * unit + header.get_height()
    pygame.draw.line(image, (184, 213, 193), (2 * unit, y), (card.width - 2 * unit, y), 2)
    for row in rows:
        y += spacing
        image.blit(row, (2 * unit, y))
        y += row.get_height()
    fit = min(0.94 * width / image.get_width(), 0.92 * height / image.get_height())
    if fit < 1:
        image = pygame.transform.smoothscale_by(image, fit)
    screen.blit(image, image.get_rect(center=screen.get_rect().center))
    return screen
