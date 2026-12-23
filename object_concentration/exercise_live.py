"""Интерактивный режим. Временные метки камеры не зависят от опроса Pygame."""

from __future__ import annotations

import os
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter_ns

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg

from .capture import CaptureAborted, _enable_dpi, cover_pygame
from .exercise import Block, HZ, metadata_for
from .exercise_eyes import Eyes
from .exercise_field import panel
from .exercise_input import Controls
from .exercise_storage import Recorder, observation_row


@dataclass
class Segment:
    block: Block
    start_ns: int
    start_tick: int
    end_ns: int | None = None

    def time_ms(self, ns):
        return self.block.offset + self.start_tick * 1000 / HZ + (ns - self.start_ns) / 1e6


class Live:
    def __init__(self, surface, controls, eyes):
        self.surface = surface
        self.controls = controls
        self.eyes = eyes
        self.clock = pg.time.Clock()
        self.segments: list[Segment] = []

    def drain(self):
        if not self.eyes:
            return
        for row in self.eyes.drain():
            # Обработка кадра могла завершиться на паузе или уже в другом блоке.
            ns = row["capture_ns"]
            for i in range(len(self.segments) - 1, -1, -1):
                seg = self.segments[i]
                if ns >= seg.start_ns:
                    if seg.end_ns is None or ns < seg.end_ns:
                        when = seg.time_ms(ns)
                        seg.block.add("gaze", when, segment=i + 1,
                                      processed_ms=seg.time_ms(row["processed_ns"]), **row)
                        recorder = seg.block.recorder
                        if recorder is not None and recorder.metadata.get("research_trial"):
                            state = seg.block.state
                            raw = self.controls.raw_axes() if self.controls is not None else {}
                            seg.block.add("observation", when, **observation_row(
                                dict(row, segment=i + 1),
                                object_xy=(state.get("object_x"), state.get("object_y")),
                                target_xy=(state.get("target_x"), state.get("target_y")),
                                hands=seg.block.hands, raw=raw))
                    break

    def stop_camera(self):
        if self.eyes:
            self.eyes.close()
            self.drain()

    def message(self, title, lines):
        panel(self.surface, title, lines)
        pg.display.flip()

    def wait(self, title, lines, seconds=None):
        self.message(title, lines)
        start = perf_counter_ns()
        while seconds is None or perf_counter_ns() - start < seconds * 1e9:
            self.drain()
            for event in pg.event.get():
                check_quit(event)
                if seconds is None and event.type == pg.KEYDOWN and event.key in (pg.K_SPACE, pg.K_RETURN):
                    return
                if event.type == pg.JOYDEVICEREMOVED:
                    self.controls.handle(event)
            self.clock.tick(60)

    def present(self, block, segment=None):
        block.field.draw(self.surface, block.feedback)
        pg.display.flip()
        if block.recorder and block.recorder.metadata.get("record_display"):
            # Три изменяемых параметра полностью описывают изображение поля.
            # Сохраняем только реально показанные состояния, не 120 шагов/с.
            at = block.ms if segment is None else segment.time_ms(perf_counter_ns())
            block.add("display", at, object_x=block.state["object_x"],
                      object_y=block.state["object_y"], highlight_active=block.state["highlight_active"])

    def run_block(self, block, seconds):
        limit = seconds * HZ
        self.controls.reset()
        while block.tick < limit:
            self.present(block)
            start = perf_counter_ns()
            segment = Segment(block, start, block.tick, start + round((limit - block.tick) * 1e9 / HZ))
            if block.number:
                self.segments.append(segment)
            try:
                action = self._active(segment, limit)
            finally:
                if block.pending and block.tick < limit:
                    block.step()
                segment.end_ns = segment.start_ns + round((block.tick - segment.start_tick) * 1e9 / HZ)
                block.release()
                self.controls.reset()
            if action == "quit":
                block.event("abort")
                raise CaptureAborted("Упражнение остановлено")
            if action == "pause" and block.tick < limit:
                block.event("pause")
                self.wait("Пауза", ["Отпустите рукоятки. Пробел — продолжить.", "Esc — завершить"])
                block.event("resume")
        block.event("block_end")

    def _active(self, seg, limit):
        block = seg.block
        action = None
        last_frame = block.tick
        while block.tick < limit:
            now = perf_counter_ns()
            target = min(limit, seg.start_tick + (now - seg.start_ns) * HZ // 1_000_000_000)
            while block.tick < target:
                block.step()
            if action and block.pending:
                self.clock.tick(HZ * 2)
                continue
            if action or block.tick == limit:
                return action
            if block.tick - last_frame >= HZ // 60:
                self.present(block, seg)
                last_frame = block.tick
            self.drain()
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    action = "quit"
                elif event.type == pg.WINDOWFOCUSLOST or (
                        event.type == pg.KEYDOWN and event.key in (pg.K_p, pg.K_SPACE)):
                    action = action or "pause"
                elif action is None:
                    # Время приёма приложением, не момент физического замыкания клавиши.
                    received = seg.time_ms(perf_counter_ns())
                    if received >= block.offset + limit * 1000 / HZ:
                        continue
                    if block.recorder and block.recorder.metadata.get("research_trial"):
                        for raw in self.controls.raw_events(event):
                            block.add("raw", received, segment=len(self.segments), **raw)
                    for hand, x, y in self.controls.handle(event):
                        # Не применяем новое воздействие задним числом при отставании рендера.
                        while block.offset + (block.tick + 1) * 1000 / HZ <= received:
                            block.step()
                        block.change(hand, x, y, received)
            self.clock.tick(HZ * 2)


def check_quit(event):
    if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
        raise CaptureAborted("Упражнение отменено")


def setup(surface, args):
    clock = pg.time.Clock()
    levels = {"easy": "Лёгкий", "normal": "Средний", "hard": "Сложный"}
    while True:
        mode = "Клавиатура · WASD и стрелки" if args.input == "keyboard" else "Геймпад · два стика"
        camera = "MediaPipe" if args.tracker == "mediapipe" else "без записи"
        panel(surface, "Удержание объекта", [
            "Удерживайте синюю полоску целиком между двумя неподвижными планками.",
            f"1   Управление: {mode}", f"2   Сложность: {levels[args.difficulty]}",
            f"3   Взгляд: {camera}", f"4 блока по {args.block_seconds} с. Пробел — пауза. Esc — выход.",
            "1, 2, 3 — изменить настройки. Enter — начать.",
        ])
        pg.display.flip()
        for event in pg.event.get():
            check_quit(event)
            if event.type != pg.KEYDOWN:
                continue
            if event.key == pg.K_1:
                args.input = "joystick" if args.input == "keyboard" else "keyboard"
            elif event.key == pg.K_2:
                keys = list(levels)
                args.difficulty = keys[(keys.index(args.difficulty) + 1) % len(keys)]
            elif event.key == pg.K_3:
                args.tracker = "none" if args.tracker == "mediapipe" else "mediapipe"
            elif event.key == pg.K_RETURN:
                return
        clock.tick(30)


def play(args, path):
    recorder = None
    status = "aborted"
    try:
        _enable_dpi()
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("Удержание объекта")
        if args.windowed:
            width, height = pg.display.get_desktop_sizes()[0]
            surface = pg.display.set_mode((min(1280, int(width * .9)), min(720, int(height * .85))))
        else:
            surface = pg.display.set_mode((0, 0), pg.FULLSCREEN)
            cover_pygame()
        pg.mouse.set_visible(False)
        setup(surface, args)
        meta = metadata_for(args, *surface.get_size())
        with ExitStack() as resources:
            controls = Controls(args.input, args.axes, args.deadzone, args.sensitivity, args.invert)
            resources.callback(controls.close)
            eyes = Eyes(args.camera, args.model) if args.tracker == "mediapipe" else None
            live = Live(surface, controls, eyes)
            if eyes:
                live.message("Подготовка камеры", ["При первом запуске загружается модель MediaPipe."])
                resources.callback(live.stop_camera)
                eyes.start()
                meta["calibration"] = eyes.calibrate(surface)
            if args.practice_seconds:
                live.wait("Тренировка", [
                    "Обе руки двигают полоску. Одинаковые команды складываются, встречные гасят друг друга.",
                    "При попадании планки станут зелёными. В части блоков цвет не изменится.",
                    f"Тренировка длится {args.practice_seconds} с и не входит в отчёт. Пробел — начать.",
                ])
                live.run_block(Block(meta, 0), args.practice_seconds)
            for number in range(1, 5):
                for remaining in (3, 2, 1):
                    live.wait(f"Блок {number} из 4", [f"Старт через {remaining} с"], 1)
                if recorder is None:
                    recorder = Recorder(path, meta)
                    print(f"Сессия: {path.resolve()}", flush=True)
                live.run_block(Block(meta, number, recorder), args.block_seconds)
            live.message("Упражнение завершено", ["Сохранение результатов…"])
        status = "completed"
    except (CaptureAborted, KeyboardInterrupt):
        print("Прохождение остановлено.")
    except (pg.error, RuntimeError, ValueError) as exc:
        if recorder is None:
            raise RuntimeError(str(exc)) from exc
        print(f"Сессия прервана: {exc}")
    finally:
        pg.quit()
        if recorder is not None:
            recorder.close(status)
    return path if recorder is not None else None
