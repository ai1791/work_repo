"""Съёмка взгляда отдельно от отрисовки и разметка сессии по времени съёмки.

capture_ns — возврат из read(), не момент экспозиции. У MediaPipe pupil —
относительный радиус радужки, quality — признак пригодности (0/1), а не
вероятность распознавания. Исходные пиксели не сглаживаем и не обрезаем.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from contextlib import ExitStack, closing
from operator import itemgetter
from pathlib import Path
from queue import Empty, SimpleQueue
from statistics import median
from threading import Event, Thread
from time import perf_counter_ns, time_ns

import numpy as np

from object_concentration import track
from object_concentration.capture import CALIBRATION_FRACTIONS, CaptureAborted


def _project(mapping: track.GazeMap, point: tuple[float, float]) -> tuple[float, float]:
    # GazeMap.apply прижимает даже очень далёкие выбросы к краю экрана.
    x, y = point
    a, b, c = mapping.x_coef
    d, e, f = mapping.y_coef
    return a * x + b * y + c, d * x + e * y + f


def _measurement(sample: track.TrackSample, mapping: track.GazeMap | None) -> dict:
    x = y = None
    valid = False
    if mapping is not None and sample.point is not None:
        x, y = _project(mapping, sample.point)
        if not (math.isfinite(x) and math.isfinite(y)):
            x = y = None
        else:
            valid = not sample.blink and 0 <= x < mapping.width and 0 <= y < mapping.height
    return dict(gaze_x=x, gaze_y=y, gaze_valid=valid, blink=sample.blink,
                openness=sample.openness, pupil=sample.pupil, quality=float(valid))


def _research_landmarks(landmarks, shape):
    """Стороны по кадру, как в track; доли кадра, не направления взгляда.

    Центр между скулами; roll по линии скул, yaw и pitch — приближённые
    наклоны осей скулы и лоб–подбородок по относительному z MediaPipe.
    Единица z примерно равна ширине кадра. Это не калиброванная поза.
    """
    data = dict(left_eye_x=None, left_eye_y=None, right_eye_x=None, right_eye_y=None,
                head_x=None, head_y=None, head_roll=None, head_yaw=None, head_pitch=None)
    if landmarks is None:
        return data

    def point(index):
        if index >= len(landmarks):
            return None
        p = landmarks[index]
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            return None
        return p

    for side, index in (("left", track._IRIS_LEFT), ("right", track._IRIS_RIGHT)):
        p = point(index)
        if p is not None:
            data[side + "_eye_x"] = float(p.x)
            data[side + "_eye_y"] = float(p.y)
    for a, b, angle in ((234, 454, "head_yaw"), (10, 152, "head_pitch")):
        p, q = point(a), point(b)
        if p is None or q is None:
            continue
        dx, dy = q.x - p.x, (q.y - p.y) * shape[0] / shape[1]
        length = math.hypot(dx, dy)
        if length < 1e-4:
            continue
        if angle == "head_yaw":
            data.update(head_x=float(p.x + q.x) / 2, head_y=float(p.y + q.y) / 2,
                        head_roll=math.degrees(math.atan2(dy, dx)))
        z1, z2 = getattr(p, "z", None), getattr(q, "z", None)
        if z1 is not None and z2 is not None and math.isfinite(z2 - z1):
            data[angle] = math.degrees(math.atan2(z2 - z1, length))
    return data


def _fit(points, checks, width, height):
    """Строим карту по медианам, проверяем на отдельных контрольных точках."""
    samples = [(median(x for x, _ in readings), median(y for _, y in readings), sx, sy)
               for (sx, sy), readings in points]
    mapping = track.fit_gaze_map(samples, width, height)
    errors = [math.dist(_project(mapping, point), target)
              for target, readings in checks for point in readings]
    median_px = median(errors)
    p90_px = float(np.percentile(errors, 90))
    diagonal = math.hypot(width, height)
    if median_px > 0.12 * diagonal or p90_px > 0.20 * diagonal:
        raise ValueError(f"Неточная калибровка: медиана ошибки {median_px:.0f} пкс, "
                         f"90-й процентиль {p90_px:.0f} пкс. Повторите, не двигая головой.")
    return mapping, {
        "points": len(points), "samples": sum(len(r) for _, r in points),
        "validation_points": len(checks), "validation_samples": len(errors),
        "median_error_px": median_px, "p90_error_px": p90_px,
        "x_coef": list(mapping.x_coef), "y_coef": list(mapping.y_coef),
    }


class Eyes:
    """Один поток владеет и камерой, и MediaPipe; потребитель — главный поток."""

    def __init__(self, camera=0, model=None, research=False):
        self._camera = camera
        self._research = research
        self._model = Path(model) if model is not None else None
        self._queue = SimpleQueue()
        self._stop = Event()
        self._ready = Event()
        self._thread = Thread(target=self._run, name="exercise-eyes", daemon=True)
        self._error = None
        self._mapping = None
        self._cutoff_ns = 0
        self._last_ns = 0

    def start(self) -> None:
        if self._stop.is_set() or self._thread.ident is not None:
            raise RuntimeError("Для новой съёмки создайте новый экземпляр Eyes")
        self._thread.start()
        if not self._ready.wait(30):
            self._stop.set()
            raise RuntimeError("Не удалось дождаться запуска MediaPipe и камеры")
        self._check()

    def _run(self) -> None:
        try:
            cv2 = track.import_cv2()
            with ExitStack() as resources:
                backend = resources.enter_context(closing(track._open_landmarker(self._model)))
                if self._stop.is_set():
                    return
                camera = track.open_camera(camera_index=self._camera, fps=60)
                resources.callback(camera.release)
                self._last_ns = perf_counter_ns()
                self._ready.set()
                failures = 0
                while not self._stop.is_set():
                    ok, frame = camera.read()
                    capture_ns = perf_counter_ns()
                    wall_ns = time_ns()
                    landmarks = None
                    if not ok or frame is None:
                        failures += 1
                        if failures >= 5:
                            raise RuntimeError("Веб-камера отключена или не отдаёт кадры")
                        # Отмечаем разрыв, не повторяя последнее положение глаз.
                        sample = track.TrackSample(None, None, None, None)
                    else:
                        failures = 0
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        landmarks = backend.landmarks(np.ascontiguousarray(rgb))
                        sample = (track._landmark_sample(landmarks) if landmarks is not None
                                  else track.TrackSample(None, None, None, None))
                    row = _measurement(sample, self._mapping)
                    if self._research:
                        row["frame_ok"] = not failures
                        row.update(_research_landmarks(landmarks, frame.shape if landmarks is not None else None))
                    processed_ns = perf_counter_ns()
                    row.update(capture_ns=capture_ns, processed_ns=processed_ns)
                    if self._research:
                        row["wall_ns"] = wall_ns
                    self._last_ns = processed_ns
                    self._queue.put((sample.point, row))
                    if failures:
                        self._stop.wait(0.05)
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Ошибка трекера взгляда: {self._error}") from self._error
        if self._last_ns and not self._stop.is_set() and perf_counter_ns() - self._last_ns > 3_000_000_000:
            self._stop.set()
            raise RuntimeError("Камера или MediaPipe не отвечает более 3 секунд")

    def _take(self):
        readings = []
        while True:
            try:
                readings.append(self._queue.get_nowait())
            except Empty:
                return readings

    def drain(self) -> list[dict]:
        """Выдать каждое измерение один раз, включая хвост после close()."""
        rows = [row for _, row in self._take() if row["capture_ns"] >= self._cutoff_ns]
        # При сбое сначала отдаём уже снятые кадры, затем сообщаем об ошибке.
        if not rows and self._thread.ident is not None and not self._stop.is_set():
            self._check()
        return rows

    def _show_target(self, surface, font, target, prompt):
        import pygame

        width, height = surface.get_size()
        surface.fill((18, 25, 36))
        text = font.render(prompt, True, (232, 240, 248))
        surface.blit(text, text.get_rect(center=(width // 2, height // 12)))
        pygame.draw.circle(surface, (250, 179, 68), target, max(9, height // 60))
        pygame.draw.circle(surface, (18, 25, 36), target, 3)
        pygame.display.flip()

    def _await_space(self, clock) -> None:
        import pygame

        # Кадры до подтверждения не входят в калибровку. Короткий запрет
        # не даёт предыдущему пробелу закрыть следующую точку.
        ignore_until = perf_counter_ns() + 250_000_000
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    raise CaptureAborted("Калибровка отменена")
                if (event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE
                        and perf_counter_ns() >= ignore_until):
                    return
            self._check()
            self._take()
            clock.tick(60)

    def _collect_target(self, clock) -> list | None:
        import pygame

        # После пробела пауза: взгляд успевает вернуться на точку после нажатия.
        settle = perf_counter_ns() + 700_000_000
        readings = []
        total = 0
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    raise CaptureAborted("Калибровка отменена")
            self._check()
            for point, row in self._take():
                if row["capture_ns"] < settle:
                    continue
                total += 1
                if point is not None and not row["blink"] and all(map(math.isfinite, point)):
                    readings.append(point)
            elapsed = perf_counter_ns() - settle
            if elapsed >= 1_200_000_000 and len(readings) >= max(8, total / 2):
                return readings
            if elapsed > 4_000_000_000:
                return None
            clock.tick(60)

    def _steady(self, readings) -> bool:
        """Отсекает точку, если взгляд за окно записи заметно сместился."""
        if len(readings) < 8:
            return False

        def spread(values):
            ordered = sorted(values)
            return ordered[(3 * len(ordered)) // 4] - ordered[len(ordered) // 4]

        xs = [point[0] for point in readings]
        ys = [point[1] for point in readings]
        return spread(xs) <= 0.06 and spread(ys) <= 0.06

    def _run_calibration(self, surface) -> dict:
        import pygame

        width, height = surface.get_size()
        font = pygame.font.SysFont("segoeui,dejavusans,arial", max(16, height // 35))
        clock = pygame.time.Clock()
        targets = CALIBRATION_FRACTIONS + ((0.34, 0.38), (0.66, 0.62))
        collected = []
        for index, (fx, fy) in enumerate(targets, 1):
            target = round(fx * (width - 1)), round(fy * (height - 1))
            prompt = (f"Точка {index}/{len(targets)}. Смотрите на неё, не двигая головой, "
                      "и нажмите пробел, не отводя взгляд. Esc — выход")
            while True:
                self._show_target(surface, font, target, prompt)
                self._await_space(clock)
                self._show_target(surface, font, target, "Держите взгляд на точке, пока она не сменится")
                readings = self._collect_target(clock)
                if readings is not None and self._steady(readings):
                    collected.append((target, readings))
                    break
                prompt = (f"Точка {index}: взгляд сместился или лицо потеряно. "
                          "Снова смотрите на точку и нажмите пробел. Esc — выход")
        self._mapping, diagnostics = _fit(collected[:-2], collected[-2:], width, height)
        self._cutoff_ns = perf_counter_ns()
        return diagnostics

    def calibrate(self, surface) -> dict:
        """Пять точек и две контрольные. Пробел записывает точку. Esc — CaptureAborted."""
        import pygame

        if not self._thread.is_alive() or self._stop.is_set():
            self._check()
            raise RuntimeError("Перед калибровкой вызовите Eyes.start()")
        width, height = surface.get_size()
        font = pygame.font.SysFont("segoeui,dejavusans,arial", max(16, height // 35))
        clock = pygame.time.Clock()
        while True:
            try:
                return self._run_calibration(surface)
            except ValueError as exc:
                print(exc, flush=True)
                self._show_target(
                    surface, font, (width // 2, height // 2),
                    f"{exc} Пробел — повторить калибровку. Esc — выход",
                )
                self._await_space(clock)

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            # Не освобождаем камеру из другого потока одновременно с read().
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError("Драйвер камеры или MediaPipe не завершил работу за 3 секунды")


def _observer(config):
    # Нужны физические размеры именно отображаемой поверхности. Глаза напротив
    # её центра; без этой геометрии пиксели в градусы не пересчитываем.
    keys = ("screen_width_px", "screen_height_px", "screen_width_mm",
            "screen_height_mm", "viewing_distance_mm")
    if any(config.get(key) is None for key in keys):
        return None
    w, h, mm_w, mm_h, distance = (float(config[key]) for key in keys)
    if not all(math.isfinite(v) and v > 0 for v in (w, h, mm_w, mm_h, distance)):
        raise ValueError("Размеры поверхности и расстояние до неё должны быть положительными")

    def direction(point):
        x = (point[0] / w - 0.5) * mm_w
        y = (point[1] / h - 0.5) * mm_h
        length = math.hypot(x, y, distance)
        return x / length, y / length, distance / length

    return direction


def _areas(row, state, geometry, margin):
    """Объект и вся каретка (зазор с двумя планками) могут перекрываться."""
    x, y = row["filtered_x"], row["filtered_y"]
    row.update(on_object=False, on_target=False)
    for name in ("object", "target"):
        cx = state.get(name + "_x", geometry.get(name + "_x"))
        cy = state.get(name + "_y", geometry.get(name + "_y"))
        if cx is None or cy is None:
            continue
        if name == "object":
            w, h = geometry["object_width"], geometry["object_height"]
        else:
            w = geometry["gap_width"]
            h = geometry["gap_height"] + 2 * geometry.get("bar_height", 0)
        row["gaze_distance_" + name] = math.hypot(x - cx, y - cy)
        row["on_" + name] = abs(x - cx) <= w / 2 + margin and abs(y - cy) <= h / 2 + margin


def _fixations(gaze, threshold, minimum):
    """I-VT: объединяем смежные медленные интервалы, включая обе крайние точки."""
    number = 0
    start = None
    for i in range(len(gaze) + 1):
        speed = gaze[i]["gaze_speed_px_s"] if i < len(gaze) else None
        if speed is not None and speed <= threshold:
            if start is None:
                start = i - 1
        elif start is not None:
            duration = gaze[i - 1]["time_ms"] - gaze[start]["time_ms"]
            if duration >= minimum:
                number += 1
                for row in gaze[start:i]:
                    row.update(fixation_id=number, fixation_duration_ms=duration)
            start = None


def annotate_gaze(gaze, physics, geometry, config) -> None:
    """Разметить по порядку съёмки, не меняя исходные координаты.

    gaze_alpha (1 отключает сглаживание), gaze_gap_ms, gaze_margin_px,
    fixation_speed_px_s, fixation_min_ms и fast_speed_px_s задаются в analysis.
    Скорость — между фильтрованными точками. fast_shift отмечает быстрый
    интервал, transition_ms — приход в другую область с последнего отсчёта
    в первой. Длительность фиксации полная, а не накопительная.
    """
    alpha = float(config.get("gaze_alpha", 0.45))
    gap = float(config.get("gaze_gap_ms", 150))
    margin = float(config.get("gaze_margin_px", 0))
    threshold = float(config.get("fixation_speed_px_s", 1000))
    minimum = float(config.get("fixation_min_ms", 100))
    fast = float(config.get("fast_speed_px_s", 2000))
    if (not 0 < alpha <= 1 or not 0 < gap < math.inf or not 0 < fast < math.inf
            or not all(0 <= v < math.inf for v in (margin, threshold, minimum))):
        raise ValueError("Некорректные параметры фильтра или порогов взгляда")
    direction = _observer(config)
    blocks = {}
    for state in physics:
        blocks.setdefault(state["block_id"], []).append(state)

    previous = area = None
    by_time = itemgetter("time_ms")
    for row in gaze:
        row.update(filtered_x=None, filtered_y=None, gaze_speed_px_s=None,
                   gaze_speed_deg_s=None, fast_shift=None, fixation_id=None,
                   fixation_duration_ms=None, on_object=None, on_target=None,
                   gaze_distance_object=None, gaze_distance_target=None, transition_ms=None)
        x, y = row.get("gaze_x"), row.get("gaze_y")
        if (not row.get("gaze_valid") or row.get("blink") or x is None or y is None
                or not math.isfinite(x) or not math.isfinite(y)):
            row["gaze_valid"] = False
            previous = area = None
            continue

        now = row["time_ms"]
        key = row["block_id"], row.get("segment")
        if previous is not None:
            old_key, last, point = previous
            dt = now - last
            if key != old_key or not 0 < dt <= gap:
                previous = area = None
        if previous is None:
            current = float(x), float(y)
        else:
            current = track.smooth_gaze(point, (x, y), alpha)
            speed = math.dist(point, current) * 1000 / dt
            row.update(gaze_speed_px_s=speed, fast_shift=speed >= fast)
            if direction is not None:
                chord = math.dist(direction(point), direction(current))
                row["gaze_speed_deg_s"] = math.degrees(2 * math.asin(min(1, chord / 2))) * 1000 / dt
        previous = key, now, current
        row["filtered_x"], row["filtered_y"] = current

        # Как в общей шкале: последнее уже показанное состояние своего блока.
        states = blocks.get(row["block_id"], ())
        index = bisect_right(states, now, key=by_time)
        _areas(row, states[index - 1] if index else {}, geometry, margin)
        on_object, on_target = row["on_object"], row["on_target"]
        if (row["gaze_distance_object"] is None or row["gaze_distance_target"] is None
                or (on_object and on_target)):
            # Не приписываем переход взгляду на совмещённые прямоугольники.
            area = None
        elif on_object or on_target:
            if area is not None and area[0] != on_object:
                row["transition_ms"] = now - area[1]
            area = on_object, now
    _fixations(gaze, threshold, minimum)
