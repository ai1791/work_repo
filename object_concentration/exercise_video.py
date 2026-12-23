"""Две дорожки MP4 из сохранённых кадров поля и общей шкалы активного времени."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pygame as pg

from .exercise_field import Field
from .exercise_storage import load_display


def frames(physics, display, timeline, fps, gap_ms):
    """Состояние на начало каждого кадра. Никогда не берём будущую точку взгляда."""
    total_ms = physics[-1]["time_ms"]
    count = math.ceil(total_ms * fps / 1000 - 1e-9)
    # У границы после паузы более поздний показ может иметь ту же метку.
    shown = sorted(display, key=lambda r: (r["time_ms"], r["block_id"]))
    i = j = 0
    block = state = visible = eye = None
    hands = {}
    for index in range(count):
        ms = index * 1000 / fps
        while i < len(timeline) and timeline[i]["time_ms"] <= ms + 1e-7:
            row = timeline[i]
            i += 1
            if row["block_id"] != block:
                block = row["block_id"]
                eye = visible = None
                hands = {"left": (0, 0), "right": (0, 0)}
            if row["source"] == "physics":
                state = row
            elif row["source"] == "controls":
                hands[row["hand"]] = (row["x"], row["y"])
            elif row["source"] == "gaze":
                eye = row if row["gaze_valid"] else None
            elif row["source"] == "events" and row["event"] in ("pause", "resume"):
                eye = None
                hands = {"left": (0, 0), "right": (0, 0)}
        while j < len(shown) and shown[j]["time_ms"] <= ms + 1e-7:
            if shown[j]["block_id"] == block:
                visible = shown[j]
            j += 1
        if state is None:
            raise ValueError("Нет начального состояния поля для видео")
        point = None
        if eye and ms - eye["time_ms"] <= gap_ms:
            point = (eye["filtered_x"], eye["filtered_y"])
        yield index, visible or state, point, hands["left"], hands["right"]


@contextmanager
def _encoder(path, size, fps):
    """Буфер поверхности заимствуется только до преобразования в YUV."""
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height = size
        codec.pix_fmt = "yuv420p"
        codec.gop_size = fps
        codec.options = {"crf": "18", "preset": "veryfast", "tune": "stillimage"}
        convert = av.video.reformatter.VideoReformatter()

        def write(surface, index):
            pixels = np.frombuffer(surface.get_buffer(), dtype=np.uint8).reshape(size[1], size[0], 4)
            frame = av.VideoFrame.from_numpy_buffer(pixels, format="bgra")
            yuv = convert.reformat(frame, format="yuv420p")
            yuv.pts = index
            for packet in stream.encode(yuv):
                container.mux(packet)

        yield write
        for packet in stream.encode():
            container.mux(packet)


class Overlay:
    """Панель вынесена за пределы игрового поля, чтобы не закрывать объект."""

    def __init__(self, size, synthetic):
        if not pg.font.get_init():
            pg.font.init()
        self.width, self.height = size
        self.unit = max(8, round(self.width / 48))
        self.surface = pg.Surface((self.width, self.height + 4 * self.unit), depth=32)
        self.font = pg.font.SysFont("segoeui,dejavusans,arial", self.unit, bold=True)
        self.synthetic = synthetic
        self.labels = {}

    def text(self, label, x, y, color):
        key = label, color
        if key not in self.labels:
            self.labels[key] = self.font.render(label, True, color)
        image = self.labels[key]
        self.surface.blit(image, image.get_rect(center=(x, y)))

    def hand(self, vector, x, label, color):
        dx, dy = vector
        level = math.hypot(dx, dy)
        y = self.height + 2 * self.unit
        radius = round(self.unit * 1.35)
        muted = "#9db2c1"
        tint = color if level else muted
        pg.draw.circle(self.surface, "#294659", (x, y), radius)
        pg.draw.circle(self.surface, tint, (x, y), radius, max(1, self.unit // 10))
        end = x + round(dx * self.unit), y + round(dy * self.unit)
        pg.draw.line(self.surface, tint, (x, y), end, max(2, self.unit // 6))
        pg.draw.circle(self.surface, tint, end, max(3, self.unit // 3))
        self.text(label, x + 4 * self.unit, y - self.unit * .65, "#ffffff")
        self.text(f"{round(level * 100)} %", x + 4 * self.unit, y + self.unit * .65, tint)

    def draw(self, clean, point, left, right, state):
        w, h, u = self.width, self.height, self.unit
        self.surface.blit(clean, (0, 0))
        if point is not None:
            center = tuple(map(round, point))
            radius = max(7, round(.72 * u))
            pg.draw.circle(self.surface, "#332441", center, radius + 2, 4)
            pg.draw.circle(self.surface, "#ffdf59", center, radius, 3)
            pg.draw.circle(self.surface, "#332441", center, 3)
        self.surface.fill("#122f42", (0, h, w, 4 * u))
        self.hand(left, round(.09 * w), "Левая", "#54e3cb")
        self.hand(right, round(.81 * w), "Правая", "#93c5ff")
        title = ("Демо  ·  " if self.synthetic else "") + f"Блок {state['block_id']}"
        title += "  ·  " + ("A" if state["feedback_enabled"] else "B")
        self.text(title, w // 2, h + 1.35 * u, "#ffffff")
        self.text("Взгляд" if point else "Нет точки взгляда", w // 2, h + 2.65 * u,
                  "#ffdf59" if point else "#9db2c1")
        return self.surface


def export_videos(path: Path, meta, physics, timeline, fps=30):
    """Кодируем после упражнения: работа кодека не влияет на реакцию и частоту камеры."""
    if fps not in (15, 30, 60):
        raise ValueError("Частота видео должна быть 15, 30 или 60 кадров/с")
    if not physics or physics[-1]["time_ms"] <= 0:
        return None
    width, height = meta["width"], meta["height"]
    factor = min(1, 1280 / width, 960 / height)
    size = tuple(max(2, 2 * round(n * factor / 2)) for n in (width, height))
    field = Field(width, height, seed=0)
    field.geometry = meta["geometry"]
    source = pg.Surface((width, height), depth=32)
    clean = source if size == source.get_size() else pg.Surface(size, depth=32)
    overlay = Overlay(size, meta["synthetic"])
    display = load_display(path)
    gap = meta["analysis"].get("gaze_gap_ms", 150)
    # Ни один ранее построенный файл не заменяется до сброса обоих кодеков.
    with TemporaryDirectory(dir=path) as folder:
        raw, replay = Path(folder) / "exercise.mp4", Path(folder) / "replay.mp4"
        with _encoder(raw, size, fps) as record, _encoder(replay, overlay.surface.get_size(), fps) as annotate:
            previous = None
            for index, state, point, left, right in frames(physics, display, timeline, fps, gap):
                key = round(state["object_x"]), round(state["object_y"]), state["highlight_active"]
                if previous != key:
                    field.draw_frame(source, *key)
                    if source is not clean:
                        pg.transform.scale(source, size, clean)
                    previous = key
                if point is not None:
                    point = point[0] * size[0] / width, point[1] * size[1] / height
                record(clean, index)
                annotate(overlay.draw(clean, point, left, right, state), index)
        for video in (raw, replay):
            os.replace(video, path / video.name)
    return path / "replay.mp4"
