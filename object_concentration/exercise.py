"""Протокол четырёх блоков, запись и повторяемый анализ эксперимента."""

from __future__ import annotations

import argparse
import math
import random
from datetime import datetime
from pathlib import Path

from .exercise_analysis import analyze
from .exercise_eyes import annotate_gaze
from .exercise_field import Field
from .exercise_input import control_row
from .exercise_storage import Recorder, build_timeline, load_session, save_results, session_lock

HZ = 120
ZERO = (0.0, 0.0)


def add_commands(commands):
    p = commands.add_parser("exercise", help="Удержание объекта двумя руками")
    p.add_argument("--output", type=Path, default=Path("sessions"), help="Родительский каталог сессий")
    add_exercise_options(p)
    report = commands.add_parser("report", help="Повторный анализ журналов упражнения")
    report.add_argument("session", type=Path)
    add_video_options(report)


def add_exercise_options(p):
    p.add_argument("--demo", action="store_true", help="Демонстрационное видео и отчёт без окна и камеры")
    p.add_argument("--input", choices=("keyboard", "joystick"), default="keyboard")
    p.add_argument("--axes", type=int, nargs=4, default=(0, 1, 2, 3), metavar=("LX", "LY", "RX", "RY"))
    p.add_argument("--invert", type=int, nargs=4, choices=(0, 1), default=(0, 0, 0, 0))
    p.add_argument("--sensitivity", type=float, default=1.0)
    p.add_argument("--deadzone", type=float, default=0.15)
    tracker = p.add_mutually_exclusive_group()
    tracker.add_argument("--tracker", choices=("mediapipe",), default="mediapipe")
    tracker.add_argument("--no-gaze", action="store_const", const="none", dest="tracker")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--model", type=Path, help="Локальный face_landmarker.task")
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--difficulty", choices=("easy", "normal", "hard"), default="normal")
    p.add_argument("--strength", type=float, help="Пиковое ускорение, пкс/с²")
    p.add_argument("--interval", type=float, help="Средняя пауза между импульсами, с")
    p.add_argument("--duration", type=float, help="Длина импульса, с")
    p.add_argument("--block-seconds", type=int, default=30)
    p.add_argument("--practice-seconds", type=int, default=10)
    p.add_argument("--seed", type=int)
    p.add_argument("--order", choices=("ABBA", "BAAB"))
    p.add_argument("--window-ms", type=int, default=3000)
    p.add_argument("--step-ms", type=int, default=100)
    p.add_argument("--threshold", type=float, default=70)
    p.add_argument("--sustain-ms", type=int, default=2000)
    p.add_argument("--weights", type=float, nargs=3, default=(0.5, 0.3, 0.2))
    p.add_argument("--fixation-speed-px-s", type=float, default=1000)
    p.add_argument("--fixation-min-ms", type=float, default=100)
    p.add_argument("--gaze-margin-px", type=float, default=0)
    add_video_options(p)


def add_video_options(command):
    video = command.add_mutually_exclusive_group()
    video.add_argument("--video-fps", choices=(15, 30, 60), type=int, default=30,
                       help="Частота MP4, по умолчанию 30 кадров/с")
    video.add_argument("--no-video", dest="video_fps", action="store_const", const=None,
                       help="Только графики и таблицы, без создания видео")


def make_report(path: Path, *, video_fps=30):
    if not (path / "metadata.json").is_file():
        raise ValueError(f"Не найдено описание сессии: {path / 'metadata.json'}")
    with session_lock(path):
        try:
            return _rebuild(path, video_fps)
        except ImportError as exc:
            raise RuntimeError("Установите зависимости из requirements-exercise.txt") from exc
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Неверный формат данных сессии: {exc}") from exc


def _rebuild(path, video_fps):
    from .exercise_report import write_report

    metadata, physics, controls, gaze, events = load_session(path)
    if not physics:
        raise ValueError("Запись не содержит измерений движения")
    annotate_gaze(gaze, physics, metadata["geometry"], metadata["analysis"])
    metrics, scores = analyze(metadata, physics, controls, gaze, events)
    timeline = build_timeline(physics, controls, gaze, events, scores)
    save_results(path, timeline, metrics)
    replay = None
    if video_fps and physics[-1]["time_ms"] > 0:
        try:
            from .exercise_video import export_videos

            print(f"Сборка двух MP4, {video_fps} кадров/с…", flush=True)
            replay = export_videos(path, metadata, physics, timeline, video_fps)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            write_report(path, metadata, timeline, metrics)
            raise RuntimeError(f"Отчёт сохранён без видео: {path / 'report.html'}. "
                               f"Ошибка MP4: {exc}. Проверьте requirements-exercise.txt.") from exc
        print(f"Поле: {(path / 'exercise.mp4').resolve()}\nПовтор: {replay.resolve()}")
    write_report(path, metadata, timeline, metrics, replay=replay)
    return metrics


def metadata_for(args, width, height):
    if args.block_seconds <= 0 or args.practice_seconds < 0:
        raise ValueError("Нужна положительная длительность блока и неотрицательная тренировка")
    seed = args.seed if args.seed is not None else random.randrange(2**32)
    order = args.order or random.Random(seed).choice(("ABBA", "BAAB"))
    config = {k: getattr(args, k) for k in (
        "window_ms", "step_ms", "threshold", "sustain_ms", "weights",
        "fixation_speed_px_s", "fixation_min_ms", "gaze_margin_px",
    )}
    field_options = dict(difficulty=args.difficulty, strength=args.strength,
                         interval=args.interval, duration=args.duration)
    geometry = Field(width, height, seed, **field_options).geometry
    meta = dict(width=width, height=height, geometry=geometry, order=order, seed=seed,
                block_seconds=args.block_seconds, synthetic=args.demo, analysis=config,
                record_display=not args.demo and bool(args.video_fps),
                tracker=args.tracker, input=args.input, field=field_options, physics_hz=HZ,
                axes=args.axes, invert=args.invert, sensitivity=args.sensitivity,
                deadzone=args.deadzone, status="recording")
    # Проверяем параметры расчёта до начала записи, а не после работы пациента.
    annotate_gaze([], [], geometry, config)
    analyze(meta, [], [], [], [])
    return meta


class Block:
    """Одинаковая сетка времени для обеих попыток пары, независимо от рендера."""

    def __init__(self, meta, number, recorder=None):
        self.recorder = recorder
        self.number = number
        self.feedback = number == 0 or meta["order"][number - 1] == "A"
        self.offset = max(0, number - 1) * meta["block_seconds"] * 1000
        self.field = Field(meta["width"], meta["height"], meta["seed"] + (number - 1) // 2,
                           **meta["field"])
        self.hands = {"left": ZERO, "right": ZERO}
        self.pending = []
        self.tick = 0
        self.state = self.field.snapshot(self.feedback)
        self.record_state()
        self.event("block_start")

    @property
    def ms(self):
        return self.offset + self.tick * 1000 / HZ

    def add(self, stream, time_ms, **data):
        if self.recorder is not None:
            self.recorder.add(stream, dict(time_ms=time_ms, block_id=self.number,
                                           feedback_enabled=self.feedback, **data))

    def event(self, name, detail=""):
        self.add("events", self.ms, event=name, detail=detail)

    def change(self, hand, x, y, received):
        previous = self.hands[hand]
        if previous != (x, y):
            self.hands[hand] = (x, y)
            self.pending.append((hand, x, y, previous, received))

    def _flush(self, applied):
        # Даже два события одной руки между шагами остаются в журнале.
        # На движение повлияло только последнее состояние каждой руки.
        last = {command[0]: i for i, command in enumerate(self.pending)}
        for i, (hand, x, y, previous, received) in enumerate(self.pending):
            row = control_row(hand, x, y, previous, received, applied, self.state)
            if i != last[hand] or received > applied:
                row.update(input_applied_time_ms=None, input_latency_ms=None)
            self.add("controls", received, **row)
        self.pending.clear()

    def release(self):
        for hand in self.hands:
            self.change(hand, 0.0, 0.0, self.ms)
        self._flush(self.ms)

    def record_state(self):
        lx, ly = self.hands["left"]
        rx, ry = self.hands["right"]
        self.add("physics", self.ms, **self.state, left_x=lx, left_y=ly, right_x=rx, right_y=ry)

    def step(self):
        if self.pending:
            self._flush(self.offset + (self.tick + 1) * 1000 / HZ)
        self.field.step(1 / HZ, self.hands["left"], self.hands["right"])
        self.tick += 1
        previous = self.state
        self.state = self.field.snapshot(self.feedback)
        self.record_state()
        if previous["object_inside"] != self.state["object_inside"]:
            self.event("enter" if self.state["object_inside"] else "exit")
        if previous["disturbance_id"] != self.state["disturbance_id"]:
            active = self.state["disturbance_id"]
            self.event("disturbance_start" if active else "disturbance_end",
                       str(active or previous["disturbance_id"]))


def demo(meta, recorder):
    """Реальная модель поля с имитацией прерывистых действий рук и камеры 30 Гц."""
    for number in range(1, 5):
        b = Block(meta, number, recorder)
        rng = random.Random(meta["seed"] + number)
        research = bool(meta.get("research_trial"))
        actions = random.Random(meta["seed"] + number + 10000) if research else rng
        sensor = random.Random(meta["seed"] + number + 20000)
        last_raw = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
        for tick in range(meta["block_seconds"] * HZ):
            s = b.state
            if tick % 36 == 0:
                dx = s["target_x"] - s["object_x"] - 0.18 * s["velocity_x"]
                dy = s["target_y"] - s["object_y"] - 0.18 * s["velocity_y"]
                scale = max(math.hypot(dx, dy), meta["width"] * 0.065)
                share = actions.choice((0.0, 0.5, 1.0, 1.0)) if math.hypot(dx, dy) > 4 else None
                for hand, weight in (("left", share), ("right", 1 - share if share is not None else None)):
                    gain = (weight or 0) / scale
                    ux, uy = dx * gain, dy * gain
                    if research and meta["input"] == "keyboard" and gain:
                        ux, uy = ((math.copysign(1., dx), 0.) if abs(dx) >= abs(dy)
                                  else (0., math.copysign(1., dy)))
                    b.change(hand, ux, uy, b.ms)
            if research and meta["input"] == "joystick" and tick % 2 == 0:
                for hand, command in b.hands.items():
                    rx, ry = (max(-1., min(1., v + sensor.gauss(0, .002))) for v in command)
                    last_raw[hand] = (rx, ry)
                    for axis, value in (("x", rx), ("y", ry)):
                        b.add("raw", b.ms, segment=number, hand=hand, axis=axis,
                              raw_x=rx, raw_y=ry, value=value)
            gaze_step = 2 if research else 4
            if tick % gaze_step == 0 and meta["tracker"] != "none":
                blink = tick % 720 in (660, 664, 668)
                prefix = "target" if tick % 240 < 90 else "object"
                x = s[prefix + "_x"] + rng.gauss(0, 3)
                y = s[prefix + "_y"] + rng.gauss(0, 3)
                if tick % 1200 > 1000:
                    x += meta["width"] * 0.22
                from time import time_ns
                wall = time_ns() if research else None
                sample = dict(segment=number, processed_ms=b.ms + 12, wall_ns=wall,
                              gaze_x=None if blink else x, gaze_y=None if blink else y,
                              gaze_valid=not blink, blink=blink)
                b.add("gaze", b.ms, **{k: v for k, v in sample.items() if research or k != "wall_ns"})
                if research:
                    from .exercise_storage import observation_row
                    raw = {}
                    if meta["input"] == "joystick":
                        raw = dict(left_raw_x=last_raw["left"][0], left_raw_y=last_raw["left"][1],
                                   right_raw_x=last_raw["right"][0], right_raw_y=last_raw["right"][1])
                    b.add("observation", b.ms, **observation_row(
                        sample, object_xy=(s["object_x"], s["object_y"]),
                        target_xy=(s["target_x"], s["target_y"]), hands=b.hands, raw=raw))
            b.step()
        b.release()
        b.event("block_end")


def run_exercise(args: argparse.Namespace) -> Path | None:
    try:
        import filelock
        import plotly.offline  # Проверить до запуска, даже при работе без камеры.
        from .exercise_live import play
    except ImportError as exc:
        raise RuntimeError("Установите зависимости из requirements-exercise.txt") from exc
    path = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not args.demo:
        return play(args, path)
    meta = metadata_for(args, 1280, 720)
    recorder = Recorder(path, meta)
    try:
        demo(meta, recorder)
    except BaseException:
        recorder.close("aborted")
        raise
    recorder.close("completed")
    return path
