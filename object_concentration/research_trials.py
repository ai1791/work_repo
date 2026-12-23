"""План исследовательских проб, общий стимул и предъявление в Pygame.

Договорённости с координатором (контракт 1.0):
- ``plan(meta, selection="all")`` возвращает плоский список блоков. ``block_id``
  начинается с 1 в каждой пробе. Длительности в плане уже умножены на
  ``meta["time_scale"]`` (1 обычно, 0.1 для короткой проверки). Частоты путей
  в плане — номинальные 0.2 и 0.4 Гц. ``stimulus_at`` делит частоту на
  ``time_scale``, чтобы за укороченный блок прошло столько же циклов. В строке
  стимула пишется уже показанная частота.
- ``stimulus_at(spec, elapsed_ms, meta)`` — состояние без ``time_ms``, одно и то
  же для живого показа и для демо. У ``cue`` и ``shape`` есть ``index`` с нуля.
- ``run_trial(live, specs, meta, emit)`` проводит одну пробу, кроме ``carriage``.
  Каретку, калибровку Eyes и переход между пробами выполняет координатор.
- Экраны инструкций, обратного отсчёта, перерыва, ввода ответа, самооценки
  и паузы не входят в ``time_ms``. Пауза и повтор блока увеличивают ``segment``.
- Сырые события джойстика читаются через ``controls.raw_events(event)`` до
  ``controls.handle(event)``. Клавиатура: поток ``raw`` пуст. В пробе ``rest``
  датчики ввода не опрашиваются.
- При смене экрана очередь камеры отбрасывается. Кадр пишется один раз и только
  если ``capture_ns`` попадает в активный сегмент, в том числе если кадр
  обработан позже.
- Повтор после блока: клавиша R до продолжения. Повтор не стирает уже записанный
  сегмент; координатор при необходимости отбирает последний сегмент блока.

Ключи ``stimulus_at`` / строки плана, общие для демо:
``kind``, ``x``, ``y``, ``radius``, ``color``, ``axis``, ``frequency_hz``,
``hand``, ``dx``, ``dy``, ``shape``, ``index``, ``path``, ``amplitude_x``,
``amplitude_y``.

Дополнительные ключи блока плана: ``title``, ``record_input``, ``cue_interval_ms``,
``shape_interval_ms``, ``shape_sequence`` (``circle``/``square``/``triangle``),
``cue_sequence`` (``hand``, ``dx``, ``dy``). Их же можно передать в
``stimulus_at`` вместе с полями выше.
"""

from __future__ import annotations

import math
import random
from time import perf_counter_ns

from .capture import CaptureAborted
from .exercise_field import panel

# rest остаётся в списке только чтобы пересчитать уже записанные визиты.
_TRIALS = (
    "equipment", "fixation_before", "pursuit", "attention", "rest",
    "posture", "voluntary_movements", "carriage", "fixation_after",
)
_PLAN = (
    "equipment", "fixation_before", "pursuit", "attention",
    "posture", "voluntary_movements", "carriage", "fixation_after",
)
_SELECTION = {
    "all": _PLAN,
    "fixation": ("fixation_before", "fixation_after"),
    "pursuit": ("pursuit",),
    "motor": ("equipment", "posture", "voluntary_movements"),
    "attention": ("attention",),
    "carriage": ("carriage",),
}
_PATHS = ("horizontal", "vertical", "diagonal", "circle", "sine")
_FREQUENCIES = (0.2, 0.4)
_SHAPES = ("circle", "square", "triangle")
_HANDS_CUE = ("left", "right", "both")
_DIRECTIONS = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
_BG = (18, 25, 36)
_FG = (232, 240, 248)
_DEFAULT_FIXATION_COLOR = (250, 179, 68)
_SENSOR_TRIALS = frozenset({"equipment", "posture", "voluntary_movements", "pursuit",
                            "fixation_before", "fixation_after"})


def plan(meta, selection="all"):
    """Плоский список блоков в порядке исследования."""
    if selection not in _SELECTION:
        raise ValueError("selection: all, fixation, pursuit, motor, attention или carriage")
    width, height = _size(meta)
    scale = _scale(meta)
    seed = _seed(meta)
    paths = _paths(meta)
    chosen = _SELECTION[selection]
    blocks = []
    if "equipment" in chosen:
        blocks.append(_block("equipment", 1, 20000, "equipment", scale,
                             title="Фон оборудования"))
    if "fixation_before" in chosen:
        for number in range(1, 4):
            blocks.append(_fixation(meta, width, height, number, scale, "Фиксация до"))
    if "pursuit" in chosen:
        number = 1
        for path in paths:
            for frequency in _FREQUENCIES:
                axis = {"horizontal": "x", "vertical": "y"}.get(path, "xy")
                blocks.append(_block(
                    "pursuit", number, 20000, "pursuit", scale,
                    title="Слежение", path=path, axis=axis, frequency_hz=frequency,
                    amplitude_x=_amplitude(width, height, path)[0],
                    amplitude_y=_amplitude(width, height, path)[1],
                    record_input=True,
                ))
                number += 1
    if "attention" in chosen:
        for number in range(1, 3):
            duration = max(1, round(30000 * scale))
            interval = max(1, round(750 * scale))
            blocks.append(_block(
                "attention", number, 30000, "shape", scale,
                title="Счёт кругов", shape_interval_ms=interval,
                shape_sequence=_shapes(seed, number, duration, interval, scale),
                record_input=False,
            ))
    if "posture" in chosen:
        for number in range(1, 3):
            blocks.append(_block("posture", number, 20000, "posture", scale,
                                 title="Удержание", record_input=True))
    if "voluntary_movements" in chosen:
        interval = max(1, round(2000 * scale))
        duration = max(1, round(20000 * scale))
        for number in range(1, 4):
            blocks.append(_block(
                "voluntary_movements", number, 20000, "cue", scale,
                title="Движения по команде", cue_interval_ms=interval,
                cue_sequence=_cues(seed, number, duration, interval, scale),
                record_input=True,
            ))
    if "carriage" in chosen:
        blocks.append(_block("carriage", 1, 4000 * meta.get("block_seconds", 30), "carriage", 1,
                             title="Каретка", record_input=True, blocks=4))
    if "fixation_after" in chosen:
        blocks.append(_fixation(meta, width, height, 1, scale, "Фиксация после",
                                name="fixation_after"))
    return blocks


def stimulus_at(spec, elapsed_ms, meta):
    """Состояние стимула на момент elapsed_ms от начала блока, без метки времени."""
    if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise ValueError("elapsed_ms должен быть конечным и неотрицательным")
    width, height = _size(meta)
    kind = spec["kind"]
    if kind == "fixation":
        x, y, radius, color = _fixation_look(spec, meta, width, height)
        return dict(kind="fixation", x=x, y=y, radius=radius, color=color)
    if kind == "pursuit":
        return _pursuit(spec, elapsed_ms, meta, width, height)
    if kind == "cue":
        interval = spec.get("cue_interval_ms") or max(1, round(2000 * _scale(meta)))
        sequence = spec.get("cue_sequence") or _cues(_seed(meta), spec.get("block_id", 1),
                                                    spec.get("duration_ms", 20000), interval, 1)
        index = min(int(elapsed_ms // interval), len(sequence) - 1)
        cue = sequence[index]
        return dict(kind="cue", index=index, hand=cue["hand"], dx=cue["dx"], dy=cue["dy"],
                    x=width / 2, y=height / 2)
    if kind == "shape":
        interval = spec.get("shape_interval_ms") or max(1, round(750 * _scale(meta)))
        sequence = spec.get("shape_sequence") or _shapes(
            _seed(meta), spec.get("block_id", 1), spec.get("duration_ms", 30000), interval, 1)
        index = min(int(elapsed_ms // interval), len(sequence) - 1)
        return dict(kind="shape", index=index, shape=sequence[index],
                    x=width / 2, y=height / 2, radius=max(18, height // 16))
    if kind in ("equipment", "rest", "posture"):
        row = dict(kind=kind, x=None, y=None)
        if kind == "posture":
            row.update(x=width / 2, y=height / 2)
        return row
    if kind == "carriage":
        return dict(kind="carriage", x=None, y=None)
    raise ValueError(f"Неизвестный вид стимула: {kind}")


def run_trial(live, specs, meta, emit):
    """Провести одну не-carriage пробу. Esc и закрытие окна — CaptureAborted."""
    import pygame as pg

    if not specs:
        raise ValueError("Нет блоков пробы")
    name = specs[0]["name"]
    if name == "carriage" or any(spec["name"] != name for spec in specs):
        raise ValueError("run_trial проводит одну пробу; каретку ведёт координатор")
    if not pg.font.get_init():
        pg.font.init()

    session = _Session(live, meta, emit, name)
    session.instructions()
    if meta.get("practice_seconds", 0) > 0:
        preview = _Session(live, meta, lambda *_: None, name)
        preview._wait("Тренировка", ["Результат не входит в исследование."], seconds=2)
        preview.run_block(dict(specs[0], duration_ms=min(specs[0]["duration_ms"],
                                                       meta["practice_seconds"] * 1000)))
    for spec in specs:
        while True:
            session.countdown(spec)
            session.run_block(spec)
            if spec["kind"] == "shape":
                session.ask_count(spec)
            action = session.break_screen(spec)
            if action != "repeat":
                break
            session.repeat(spec)
    session.ask_rating()


def run_carriage(live, meta, recorder):
    """Запись показанных кадров и оценка внимания после каждого блока, вне таймера."""
    from .exercise import Block

    live.wait("Удержание объекта", [
        "Держите полоску целиком между планками. В части блоков они меняют цвет.",
        _control_hint(meta),
        "Пробел — старт или пауза. Esc — завершить.",
    ])
    if meta["practice_seconds"]:
        live.wait("Тренировка", ["Результат не входит в исследование."], 2)
        live.run_block(Block(meta, 0), meta["practice_seconds"])
    try:
        for number in range(1, 5):
            for countdown in (3, 2, 1):
                live.wait(f"Блок {number} из 4", [f"Старт через {countdown} с"], 1)
            block = Block(meta, number, recorder)
            live.run_block(block, meta["block_seconds"])
            answer = _read_number(live, live.drain, "Самооценка", _RATING, 0, 10)
            block.event("rating", answer)
    finally:
        live.drain()
        live.segments.clear()


_RATING = ["Насколько вы были сосредоточены на задании от 0 до 10?",
           "0 — совсем не сосредоточен, 10 — полностью. Enter — подтвердить."]


class _Session:
    def __init__(self, live, meta, emit, name):
        self.live = live
        self.meta = meta
        self.emit = emit
        self.name = name
        self.trial_ms = 0.0
        self.segment = 0
        self.segments = []
        self.seen_capture = set()
        self.hands = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
        self.raw = dict.fromkeys(("left_raw_x", "left_raw_y", "right_raw_x", "right_raw_y"))
        self.object = (None, None)
        self.font = None

    def instructions(self):
        self._flush_camera(keep_recorded=False)
        self._wait(self.name and _title(self.name), _instruction_lines(self.name, self.meta))

    def countdown(self, spec):
        for remaining in (3, 2, 1):
            self._flush_camera(keep_recorded=True)
            self._wait(
                f"{spec['title']} · блок {spec['block_id']}",
                [f"Старт через {remaining} с", "Esc — выход"],
                seconds=1,
            )

    def break_screen(self, spec):
        self._flush_camera(keep_recorded=True)
        return self._wait(
            "Перерыв",
            [f"Блок {spec['block_id']} завершён.",
             "Пробел — продолжить. R — повторить этот же блок, а не начать следующее задание.",
             "Esc — выход."],
            allow_repeat=True,
        )

    def repeat(self, spec):
        self._event(self.trial_ms, spec["block_id"], "repeat", str(spec["block_id"]))

    def run_block(self, spec):
        import pygame as pg

        self._flush_camera(keep_recorded=True)
        self.segment += 1
        if self.live.controls is not None and spec.get("record_input"):
            self.live.controls.reset()
            self.hands = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
        limit = spec["duration_ms"]
        start_ns = perf_counter_ns()
        origin = self.trial_ms
        segment = {"block_id": spec["block_id"], "segment": self.segment,
                   "start_ns": start_ns, "end_ns": start_ns + round(limit * 1e6), "origin_ms": origin}
        self.segments.append(segment)
        self._event(origin, spec["block_id"], "block_start", self.name)
        last_key = None
        try:
            while True:
                now = perf_counter_ns()
                elapsed = (now - start_ns) / 1e6
                if elapsed >= limit:
                    break
                state = stimulus_at(spec, elapsed, self.meta)
                self._draw(spec, state, max(0.0, limit - elapsed))
                shown = perf_counter_ns()
                shown_elapsed = (shown - start_ns) / 1e6
                if shown_elapsed >= limit:
                    break
                key = _stimulus_key(state)
                if key != last_key or spec["kind"] == "pursuit":
                    self._stimulus(origin + shown_elapsed, spec["block_id"], state)
                    last_key = key
                self._collect_gaze()
                action = self._poll(spec, origin, start_ns, limit)
                if action == "quit":
                    self._event(origin + min(limit, (perf_counter_ns() - start_ns) / 1e6),
                                spec["block_id"], "abort", "")
                    raise CaptureAborted("Проба остановлена")
                if action == "pause":
                    active = min(limit, (perf_counter_ns() - start_ns) / 1e6)
                    segment["end_ns"] = start_ns + round(active * 1e6)
                    self.trial_ms = origin + active
                    self._event(self.trial_ms, spec["block_id"], "pause", "")
                    self._flush_camera(keep_recorded=True)
                    self._release_hands(spec, self.trial_ms)
                    self._wait("Пауза", ["Отпустите рукоятки, если они в руках.",
                                         "Пробел — продолжить.", "Esc — выход"])
                    self._event(self.trial_ms, spec["block_id"], "resume", "")
                    self.segment += 1
                    resumed = perf_counter_ns()
                    start_ns = resumed - round(active * 1e6)
                    segment = {"block_id": spec["block_id"], "segment": self.segment,
                               "start_ns": resumed, "end_ns": start_ns + round(limit * 1e6),
                               "origin_ms": self.trial_ms}
                    self.segments.append(segment)
                    if self.live.controls is not None and spec.get("record_input"):
                        self.live.controls.reset()
                        self.hands = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
                    last_key = None
                self.live.clock.tick(60)
        finally:
            end = perf_counter_ns()
            active = min(limit, max(0.0, (end - start_ns) / 1e6))
            segment["end_ns"] = min(segment["end_ns"], end)
            self.trial_ms = segment["origin_ms"] + (segment["end_ns"] - segment["start_ns"]) / 1e6
            self._release_hands(spec, self.trial_ms)
            self._grace_gaze()
            self._event(self.trial_ms, spec["block_id"], "block_end", self.name)
            pg.event.pump()

    def ask_count(self, spec):
        self._flush_camera(keep_recorded=True)
        text = self._read_number(
            "Ответ исследователя",
            ["Введите число кругов и нажмите Enter.", "Только цифры. Esc — выход."],
            minimum=0, maximum=None,
        )
        self._event(self.trial_ms, spec["block_id"], "response", text)

    def ask_rating(self):
        self._flush_camera(keep_recorded=True)
        text = self._read_number("Самооценка", _RATING, minimum=0, maximum=10)
        block_id = self.segments[-1]["block_id"] if self.segments else 1
        self._event(self.trial_ms, block_id, "rating", text)

    def _poll(self, spec, origin, start_ns, limit):
        import pygame as pg

        action = None
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                return "quit"
            if event.type == pg.WINDOWFOCUSLOST or (
                    event.type == pg.KEYDOWN and event.key in (pg.K_p, pg.K_SPACE)):
                action = action or "pause"
                continue
            if action or not spec.get("record_input") or self.live.controls is None:
                continue
            received_ns = perf_counter_ns()
            received = origin + (received_ns - start_ns) / 1e6
            if received > origin + limit:
                continue
            raw = _raw_events(self.live.controls, event)
            for row in raw:
                item = dict(row)
                item.update(time_ms=received, block_id=spec["block_id"], segment=self.segment)
                self.emit("raw", item)
                hand = item.get("hand")
                if hand in ("left", "right"):
                    self.raw[hand + "_raw_x"] = item.get("raw_x")
                    self.raw[hand + "_raw_y"] = item.get("raw_y")
            for hand, x, y in self.live.controls.handle(event):
                previous = self.hands[hand]
                if previous == (x, y):
                    continue
                self.hands[hand] = (x, y)
                if (x, y) == (0.0, 0.0):
                    kind = "release"
                elif previous == (0.0, 0.0):
                    kind = "press"
                else:
                    kind = "change"
                self.emit("controls", {
                    "time_ms": received, "block_id": spec["block_id"], "segment": self.segment,
                    "hand": hand, "x": x, "y": y, "input_event": kind,
                    "input_received_time_ms": received, "input_applied_time_ms": received,
                    "input_latency_ms": 0.0, "opposes": None, "toward_target": None,
                })
        return action

    def _release_hands(self, spec, when):
        if not spec.get("record_input"):
            return
        for hand, previous in list(self.hands.items()):
            if previous == (0.0, 0.0):
                continue
            self.hands[hand] = (0.0, 0.0)
            self.emit("controls", {
                "time_ms": when, "block_id": spec["block_id"], "segment": self.segment,
                "hand": hand, "x": 0.0, "y": 0.0, "input_event": "release",
                "input_received_time_ms": when, "input_applied_time_ms": when,
                "input_latency_ms": 0.0, "opposes": None, "toward_target": None,
            })

    def _grace_gaze(self):
        # Кадр мог быть снят в конце блока и обработан уже после него.
        if self.live.eyes is None:
            return
        deadline = perf_counter_ns() + 120_000_000
        idle = 0
        while perf_counter_ns() < deadline and idle < 2:
            before = len(self.seen_capture)
            self._collect_gaze()
            idle = idle + 1 if len(self.seen_capture) == before else 0
            self.live.clock.tick(60)

    def _collect_gaze(self):
        eyes = self.live.eyes
        if eyes is None:
            return
        for row in eyes.drain():
            capture = row.get("capture_ns")
            if capture is None or capture in self.seen_capture:
                continue
            chosen = None
            for segment in reversed(self.segments):
                if capture < segment["start_ns"]:
                    continue
                if segment["end_ns"] is None or capture < segment["end_ns"]:
                    chosen = segment
                    break
                break
            if chosen is None:
                continue
            self.seen_capture.add(capture)
            item = dict(row)
            item["time_ms"] = chosen["origin_ms"] + (capture - chosen["start_ns"]) / 1e6
            item["block_id"] = chosen["block_id"]
            item["segment"] = chosen["segment"]
            processed = row.get("processed_ns")
            if processed is not None:
                item["processed_ms"] = chosen["origin_ms"] + (processed - chosen["start_ns"]) / 1e6
            self.emit("gaze", item)
            from .exercise_storage import observation_row
            self.emit("observation", dict(observation_row(
                item, object_xy=self.object, target_xy=self.object,
                hands=self.hands, raw=self.raw),
                time_ms=item["time_ms"], block_id=item["block_id"], feedback_enabled=None))

    def _flush_camera(self, keep_recorded):
        # Смена экрана: очередь очищается. Кадр остаётся только если он снят
        # внутри уже записанного сегмента и ещё не выдавался.
        if keep_recorded:
            self._collect_gaze()
            return
        eyes = self.live.eyes
        if eyes is not None:
            eyes.drain()

    def _stimulus(self, time_ms, block_id, state):
        row = {key: state[key] for key in state}
        row.update(time_ms=time_ms, block_id=block_id, segment=self.segment)
        if state.get("x") is not None and state.get("y") is not None:
            self.object = (state["x"], state["y"])
        self.emit("stimulus", row)

    def _event(self, time_ms, block_id, event, detail):
        self.emit("events", {
            "time_ms": time_ms, "block_id": block_id, "segment": self.segment or 1,
            "event": event, "detail": detail,
        })

    def _draw(self, spec, state, remain_ms=None):
        import pygame as pg

        surface = self.live.surface
        width, height = surface.get_size()
        surface.fill(_BG)
        kind = state["kind"]
        if kind == "fixation":
            color = tuple(state["color"])
            pg.draw.circle(surface, color, (round(state["x"]), round(state["y"])), int(state["radius"]))
            pg.draw.circle(surface, _BG, (round(state["x"]), round(state["y"])), max(2, int(state["radius"]) // 4))
        elif kind == "pursuit":
            pg.draw.circle(surface, (90, 196, 255), (round(state["x"]), round(state["y"])),
                           max(8, height // 70))
        elif kind == "shape":
            self._draw_shape(surface, state)
        elif kind == "cue":
            self._draw_cue(surface, state)
        elif kind == "posture":
            pg.draw.line(surface, _FG, (width // 2 - 16, height // 2), (width // 2 + 16, height // 2), 2)
            pg.draw.line(surface, _FG, (width // 2, height // 2 - 16), (width // 2, height // 2 + 16), 2)
            self._caption(surface, self._timed(
                "Держите руки спокойно, клавиши не нажимайте"
                if self.meta.get("input") == "keyboard" else "Держите геймпад спокойно",
                remain_ms))
        elif kind == "rest":
            self._caption(surface, self._timed("Отдых. Руки не трогают управление", remain_ms))
        elif kind == "equipment":
            self._caption(surface, self._timed(
                "Фон. Клавиши не нажимайте"
                if self.meta.get("input") == "keyboard" else "Фон. Стики лежат на столе",
                remain_ms))
        pg.display.flip()

    def _timed(self, text, remain_ms):
        if remain_ms is None:
            return text
        seconds = max(0, int((remain_ms + 999) // 1000))
        tail = f"Осталось {seconds} с"
        return f"{text}  {tail}" if text else tail

    def _draw_shape(self, surface, state):
        import pygame as pg

        x, y, radius = round(state["x"]), round(state["y"]), int(state["radius"])
        color = (240, 210, 90)
        if state["shape"] == "circle":
            pg.draw.circle(surface, color, (x, y), radius)
        elif state["shape"] == "square":
            pg.draw.rect(surface, color, pg.Rect(x - radius, y - radius, 2 * radius, 2 * radius))
        else:
            pg.draw.polygon(surface, color, [(x, y - radius), (x - radius, y + radius),
                                             (x + radius, y + radius)])

    def _draw_cue(self, surface, state):
        names = {"left": "Левая рука", "right": "Правая рука", "both": "Обе руки"}
        arrows = {( -1.0, 0.0): "влево", (1.0, 0.0): "вправо",
                  (0.0, -1.0): "вверх", (0.0, 1.0): "вниз"}
        direction = arrows.get((state["dx"], state["dy"]), "")
        self._caption(surface, f"{names.get(state['hand'], state['hand'])}: {direction}")

    def _caption(self, surface, text):
        import pygame as pg

        if self.font is None:
            self.font = pg.font.SysFont("segoeui,dejavusans,arial", max(18, surface.get_height() // 22))
        image = self.font.render(text, True, _FG)
        surface.blit(image, image.get_rect(center=(surface.get_width() // 2, surface.get_height() // 5)))

    def _wait(self, title, lines, seconds=None, allow_repeat=False):
        import pygame as pg

        panel(self.live.surface, title, lines)
        pg.display.flip()
        start = perf_counter_ns()
        while seconds is None or perf_counter_ns() - start < seconds * 1e9:
            # Инструкции не записываются: кадры этого экрана отбрасываются.
            # Поздний кадр закрытого сегмента ещё можно записать; чужой экран — нет.
            self._collect_gaze()
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    raise CaptureAborted("Проба отменена")
                if seconds is None and event.type == pg.KEYDOWN:
                    if event.key in (pg.K_SPACE, pg.K_RETURN):
                        return "continue"
                    if allow_repeat and event.key == pg.K_r:
                        return "repeat"
            self.live.clock.tick(30)
        return "continue"

    def _read_number(self, title, lines, minimum, maximum):
        return _read_number(self.live, self._collect_gaze, title, lines, minimum, maximum)


def _read_number(live, drain, title, lines, minimum, maximum):
    import pygame as pg

    keys = {getattr(pg, prefix + str(i)): str(i) for prefix in ("K_", "K_KP") for i in range(10)}
    digits = ""
    while True:
        shown = list(lines) + [f"Ввод: {digits or '—'}"]
        panel(live.surface, title, shown)
        pg.display.flip()
        drain()
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                raise CaptureAborted("Проба отменена")
            if event.type != pg.KEYDOWN:
                continue
            if event.key in (pg.K_RETURN, pg.K_KP_ENTER) and digits:
                value = int(digits)
                if value >= minimum and (maximum is None or value <= maximum):
                    return str(value)
                digits = ""
            elif event.key == pg.K_BACKSPACE:
                digits = digits[:-1]
            elif event.key in keys and len(digits) < 4:
                digits += keys[event.key]
        live.clock.tick(30)


def _raw_events(controls, event):
    method = getattr(controls, "raw_events", None)
    if method is None:
        raise RuntimeError("Для записи сырого ввода нужен Controls.raw_events")
    return method(event)


def _block(name, block_id, duration_ms, kind, scale, **extra):
    row = {
        "name": name, "block_id": block_id,
        "duration_ms": max(1, round(duration_ms * scale)),
        "kind": kind, "record_input": extra.pop("record_input", name in _SENSOR_TRIALS),
    }
    row.update(extra)
    return row


def _fixation(meta, width, height, number, scale, title, name="fixation_before"):
    x, y, radius, color = _fixation_look({}, meta, width, height)
    return _block(name, number, 20000, "fixation", scale, title=title,
                  x=x, y=y, radius=radius, color=list(color), record_input=True)


def _fixation_look(spec, meta, width, height):
    radius = spec.get("radius", meta.get("fixation_radius", max(6, round(min(width, height) * 0.012))))
    color = spec.get("color", meta.get("fixation_color", _DEFAULT_FIXATION_COLOR))
    position = spec.get("position", meta.get("fixation_position"))
    if position is None:
        x = spec.get("x", width / 2)
        y = spec.get("y", height / 2)
    else:
        x, y = position
    color = tuple(int(v) for v in color)
    if not (1 <= radius <= min(width, height) / 2 and 0 <= x <= width and 0 <= y <= height):
        raise ValueError("Размер или положение точки фиксации вне поля")
    if len(color) != 3 or any(v < 0 or v > 255 for v in color):
        raise ValueError("Цвет фиксации — три канала 0..255")
    return float(x), float(y), float(radius), color


def _pursuit(spec, elapsed_ms, meta, width, height):
    path = spec.get("path", "horizontal")
    # План уже сократил блок. Частота растёт обратно масштабу, число циклов сохраняется.
    frequency = float(spec["frequency_hz"]) / _scale(meta)
    ax = float(spec.get("amplitude_x", _amplitude(width, height, path)[0]))
    ay = float(spec.get("amplitude_y", _amplitude(width, height, path)[1]))
    phase = math.tau * frequency * elapsed_ms / 1000
    cx, cy = width / 2, height / 2
    if path == "horizontal":
        x, y, axis = cx + ax * math.sin(phase), cy, "x"
    elif path == "vertical":
        x, y, axis = cx, cy + ay * math.sin(phase), "y"
    elif path == "diagonal":
        x, y, axis = cx + ax * math.sin(phase), cy + ay * math.sin(phase), "xy"
    elif path == "circle":
        # В момент 0 точка в правой крайней позиции окружности.
        x, y, axis = cx + ax * math.cos(phase), cy + ay * math.sin(phase), "xy"
    elif path == "sine":
        x, y, axis = cx + ax * math.sin(phase), cy + ay * math.sin(2 * phase), "xy"
    else:
        raise ValueError(f"Неизвестный путь слежения: {path}")
    return dict(kind="pursuit", x=x, y=y, axis=axis, frequency_hz=frequency, path=path,
                amplitude_x=ax, amplitude_y=ay)


def _amplitude(width, height, path):
    ax = width * 0.32
    ay = height * 0.28
    if path == "horizontal":
        return ax, 0.0
    if path == "vertical":
        return 0.0, ay
    if path == "circle":
        radius = min(ax, ay)
        return radius, radius
    return ax, ay


def _shapes(seed, block_id, duration_ms, interval, scale):
    del scale
    count = max(1, math.ceil(duration_ms / interval))
    rng = random.Random(seed + 1009 * block_id)
    sequence = [rng.choice(_SHAPES) for _ in range(count)]
    if "circle" not in sequence:
        sequence[rng.randrange(count)] = "circle"
    if count > 1 and len(set(sequence)) == 1:
        sequence[-1] = "square" if sequence[0] != "square" else "triangle"
    return sequence


def _cues(seed, block_id, duration_ms, interval, scale):
    del scale
    count = max(1, math.ceil(duration_ms / interval))
    rng = random.Random(seed + 9176 * block_id)
    hands = []
    while len(hands) < count:
        chunk = list(_HANDS_CUE)
        rng.shuffle(chunk)
        hands.extend(chunk)
    hands = hands[:count]
    # Баланс начала: первый ход задаётся seed, а не случайной перестановкой блока.
    start = _HANDS_CUE[(seed + block_id - 1) % 3]
    if hands[0] != start:
        index = hands.index(start)
        hands[0], hands[index] = hands[index], hands[0]
    sequence = []
    for hand in hands:
        dx, dy = rng.choice(_DIRECTIONS)
        sequence.append({"hand": hand, "dx": dx, "dy": dy})
    return sequence


def _control_hint(meta):
    if meta.get("input") == "keyboard":
        return "Левая рука — WASD, правая — стрелки."
    return "Управление — два стика геймпада."


def _instruction_lines(name, meta):
    common = ["Пробел — начать. Во время пробы пробел или P — пауза, Esc — выход.",
              "После блока можно продолжить или нажать R для повтора."]
    keyboard = meta.get("input") == "keyboard"
    hints = {
        "equipment": (["Не нажимайте клавиши. Экран останется таким 20 секунд.",
                       "Это запись фона, а не задание с полоской. После блока пробел продолжит визит."]
                      if keyboard else
                      ["Положите геймпад на стол и не трогайте стики. Экран останется таким 20 секунд.",
                       "Это запись фона, а не задание с полоской. После блока пробел продолжит визит."]),
        "fixation_before": ["Смотрите на неподвижную точку, не двигая головой.",
                            _fixation_hint(meta)],
        "fixation_after": ["Снова смотрите на неподвижную точку.", _fixation_hint(meta)],
        "pursuit": ["Следите взглядом за движущейся точкой.",
                    "Голову держите неподвижно."],
        "attention": ["Считайте только круги среди появляющихся фигур.",
                      "Управление не используется. Число вводит исследователь."],
        "rest": ["Положите руки и дайте им отдохнуть.",
                 "Датчики управления в этой пробе не опрашиваются. Идёт только наблюдение."],
        "posture": (["Положите руки на клавиши и не нажимайте их."] if keyboard else
                    ["Возьмите геймпад и держите его без намеренных отклонений стиков."]),
        "voluntary_movements": ["Выполняйте команду той рукой, которая указана на экране.",
                                _control_hint(meta),
                                "Команда меняется каждые 2 секунды. После движения вернитесь в нейтраль."],
    }
    return hints.get(name, []) + common


def _fixation_hint(meta):
    radius = meta.get("fixation_radius", "по умолчанию")
    return f"Размер, цвет и положение точки задаются протоколом. Радиус сейчас: {radius}."


def _title(name):
    return {
        "equipment": "Фон оборудования",
        "fixation_before": "Фиксация до",
        "pursuit": "Слежение",
        "attention": "Внимание",
        "rest": "Отдых",
        "posture": "Удержание позы",
        "voluntary_movements": "Произвольные движения",
        "fixation_after": "Фиксация после",
    }.get(name, name)


def _stimulus_key(state):
    return tuple(sorted((key, _freeze(value)) for key, value in state.items()))


def _freeze(value):
    if isinstance(value, list):
        return tuple(value)
    return value


def _size(meta):
    width, height = int(meta["width"]), int(meta["height"])
    if width < 100 or height < 50:
        raise ValueError("Минимальный размер поля — 100×50")
    return width, height


def _scale(meta):
    scale = float(meta.get("time_scale", 1))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("time_scale должен быть положительным")
    return scale


def _seed(meta):
    return int(meta.get("seed", 0))


def _paths(meta):
    paths = meta.get("pursuit_paths", ["horizontal", "vertical"])
    if not paths or any(path not in _PATHS for path in paths):
        raise ValueError("pursuit_paths: horizontal, vertical, diagonal, circle, sine")
    return list(paths)
