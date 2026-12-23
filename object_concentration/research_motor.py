"""Действия двух рук: анализ событий, а не реконструкция аппаратного опроса.

analyze_motor(trial) принимает потоки по RESEARCH_CONTRACT.md. Внешний источник
может передать те же controls (нормированные изменения команды) и/или raw
(снимок raw_x, raw_y при событии оси). Времена — активные мс приёма приложением.
Ни разность меток, ни число строк не определяют частоту опроса устройства.

* После сброса команда u=(x,y) нулевая. На [t_i,t_{i+1}) удерживается последняя
  команда, включая интервалы без событий. Активация — переход 0 → |u|>0.
  active_ms = Σ dt при |u|>0, mean_activation_ms = active_ms / число активаций,
  effort_ms = Σ |u| dt (не сила), share_pct = 100 effort / Σ effort двух рук.
  Средние E взвешены по времени, включая нейтраль; rms = √E|u|²,
  std = √(E|u|² − |Eu|²) — двумерный разброс относительно среднего вектора.
  Для raw_* те же моменты имеют равные веса СОБЫТИЙ, включая мёртвую зону:
  частые изменения представлены сильнее, чем удержание. Нет событий — нет
  оценки датчика. Длительность не достраивается до плановой. Метка release
  точно на границе паузы/конца трактуется как служебный сброс регистратора.
* path_length = Σ |Δu|; turns — соседние ненулевые шаги под углом ≥90°
  (скалярное произведение ≤0). v = Δu/Δt между событиями, a = Δv/Δt между
  серединами интервалов, время в секундах. Среднее и максимум модулей — по
  наблюдаемым разностям. smoothness = 1 − Σ|Δv|/Σ(|v_i|+|v_{i−1}|) в [0,1]:
  постоянная скорость даёт 1, разворот на 180° даёт 0. Равные метки не дают
  скорости. Это характеристики последовательности изменений, не движения
  между ними. Паузы, границы блоков и невалидные точки разрывают траекторию.
* goal = u·g, g — единичный вектор к цели или по подсказке; compensation =
  u·c, c направлен против возмущения. Остаток r = u − (u·g)g, при отсутствии
  g используем c, без обоих направлений r=u (в частности posture/equipment).
  residual = g_x u_y − g_y u_x (либо с c вместо g), без направления — r_x.
  Знак сохранён, чтобы модуль не удваивал частоту колебаний; обе компоненты
  доступны в residual_x, residual_y. Отклонение математическое: ни намерение,
  ни источник колебаний из него не следуют.
* Реакция — от первой записи cue / нового disturbance_id до первой НОВОЙ
  команды с положительной проекцией по заданию или против возмущения.
  Окно заканчивается следующей подсказкой / возмущением либо концом сегмента.
  Стабилизация — время от стимула до последнего входа после ответа, если
  условие выполнено до конца окна. Для cue это сектор ±45° (геометрическая
  граница между продольной и поперечной командами), overshoot_deg — наибольший
  угол по другую сторону от оси относительно первого ответа (без начального
  отклонения сторона не определена). other_active_ms — суммарная активность
  второй руки в окнах односторонних заданий данной руке. Для каретки
  условие — object_inside, overshoot_px — максимальный заход центра каретки
  за центр цели вдоль направления к ней при ответе. Это общий результат обеих
  рук и физики, привязанный ко времени ответа, не эффект одной руки.
"""

import math
from dataclasses import dataclass
from itertools import groupby
from statistics import fmean


_HANDS = ("left", "right")
_ZERO = (0.0, 0.0)


def _vector(x, y):
    if all(isinstance(n, (int, float)) and math.isfinite(n) for n in (x, y)):
        return x, y
    return None


def _unit(v):
    if v and (length := math.hypot(*v)):
        return v[0] / length, v[1] / length
    return None


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _mean(values):
    measured = [v for v in values if v is not None]
    return fmean(measured) if measured else None


def _segments(trial):
    """Группировка в том числе старых журналов без segment у controls."""
    rows = []
    ends = {(e["block_id"], e["time_ms"]) for e in trial.get("events", ())
            if e.get("event") in ("pause", "abort", "block_end")}
    for stream in ("events", "physics", "stimulus", "raw", "controls"):
        for row in trial.get(stream, ()):
            t = row["time_ms"]
            if not math.isfinite(t):
                continue
            event = row.get("event")
            if stream == "events" and event not in (
                    "block_start", "block_end", "abort", "pause", "resume"):
                continue
            if row.get("input_event") == "release" and (row["block_id"], t) in ends:
                continue
            # В одной точке сначала закрываем предыдущее окно, затем открываем новое.
            priority = {"pause": -2, "resume": -1, "block_end": 1, "abort": 1}.get(event, 0)
            rows.append((row["block_id"], t, priority, stream, row))
    rows.sort(key=lambda item: item[:3])
    for block, group in groupby(rows, key=lambda item: item[0]):
        chunk = []
        current = None
        paused = False
        for _, t, _, stream, row in group:
            event = row.get("event")
            if paused and event != "resume":
                continue
            # resume может быть записан до увеличения номера сегмента.
            segment = None if event == "resume" else row.get("segment")
            if chunk and segment is not None and current is not None and segment != current:
                yield block, current, chunk
                chunk = []
            if segment is not None:
                current = segment
            chunk.append((t, stream, row))
            if event in ("pause", "abort", "block_end"):
                yield block, current, chunk
                chunk, current = [], None
                paused = True
            elif event == "resume":
                paused = False
        if chunk:
            yield block, current, chunk


def _moments(samples):
    """Пары (вектор, вес): длительность команды либо единица для события."""
    total = sum(w for _, w in samples)
    mean_x = mean_y = mean_magnitude = rms = std = None
    if total:
        mean_x = math.fsum(v[0] * w for v, w in samples) / total
        mean_y = math.fsum(v[1] * w for v, w in samples) / total
        mean_magnitude = math.fsum(math.hypot(*v) * w for v, w in samples) / total
        rms = math.sqrt(math.fsum(_dot(v, v) * w for v, w in samples) / total)
        std = math.sqrt(math.fsum(math.dist(v, (mean_x, mean_y)) ** 2 * w
                                  for v, w in samples) / total)
    return dict(mean_x=mean_x, mean_y=mean_y, mean_magnitude=mean_magnitude,
                max_magnitude=max((math.hypot(*v) for v, _ in samples), default=None),
                rms=rms, std=std)


def _dynamics(paths):
    distance = changes = scale = 0.0
    turns = 0
    speeds, accelerations = [], []
    for path in paths:
        step = velocity = middle = None
        for (t0, u0), (t1, u1) in zip(path, path[1:]):
            delta = u1[0] - u0[0], u1[1] - u0[1]
            distance += math.hypot(*delta)
            if delta != _ZERO:
                if step is not None and _dot(step, delta) <= 0:
                    turns += 1
                step = delta
            # t0=None — известная начальная нейтраль, но не отсчёт датчика.
            if t0 is None or t1 <= t0:
                velocity = None
                continue
            dt = (t1 - t0) / 1000
            v = delta[0] / dt, delta[1] / dt
            mid = (t0 + t1) / 2
            speeds.append(math.hypot(*v))
            if velocity is not None and mid > middle:
                change = math.dist(v, velocity)
                accelerations.append(1000 * change / (mid - middle))
                changes += change
                scale += math.hypot(*v) + math.hypot(*velocity)
            velocity, middle = v, mid
    return dict(path_length=distance, turns=turns, mean_speed=_mean(speeds),
                max_speed=max(speeds, default=None), mean_acceleration=_mean(accelerations),
                max_acceleration=max(accelerations, default=None),
                smoothness=max(0.0, 1 - changes / scale) if scale else None)


def _project(u, goal, compensation):
    if u is None:
        return dict.fromkeys(("x", "y", "magnitude", "goal", "compensation",
                              "residual", "residual_x", "residual_y"))
    ref = goal or compensation
    residual = _cross(ref, u) if ref else u[0]
    rx, ry = (-ref[1] * residual, ref[0] * residual) if ref else u
    return dict(x=u[0], y=u[1], magnitude=math.hypot(*u),
                goal=_dot(goal, u) if goal else None,
                compensation=_dot(compensation, u) if compensation else None,
                residual=residual, residual_x=rx, residual_y=ry)


@dataclass
class _Response:
    kind: str
    hand: str
    start: float
    direction: tuple | None
    single: bool = False
    reaction: float | None = None
    stable: float | None = None
    overshoot: float | None = None
    initial_angle: float | None = None
    initial_goal: tuple | None = None
    other_ms: float = 0.0

    def update(self, t, u, changed, error, inside):
        cue = self.kind == "cue"
        goal = _unit(error)
        if self.reaction is None:
            if not changed or not u or not any(
                    d and _dot(d, u) > 0 for d in (self.direction, goal)):
                return
            self.reaction = t - self.start
            self.initial_goal = goal
        if cue:
            if u is None or u == _ZERO:
                self.stable = None
                return
            along, across = _dot(self.direction, u), _cross(self.direction, u)
            angle = math.degrees(math.atan2(across, along))
            if self.initial_angle is None:
                self.initial_angle = angle
            if self.initial_angle:
                excursion = abs(angle) if angle * self.initial_angle < 0 else 0.0
                self.overshoot = max(self.overshoot or 0.0, excursion)
            inside = along >= abs(across)
        elif error and self.initial_goal:
            self.overshoot = max(self.overshoot or 0.0, -_dot(self.initial_goal, error))
        if not inside:
            self.stable = None
        elif self.stable is None:
            self.stable = t - self.start

    def result(self, block, segment, end):
        return dict(block_id=block, segment=segment, time_ms=self.start, end_ms=end,
                    kind=self.kind, hand=self.hand, reaction_ms=self.reaction,
                    overshoot_deg=self.overshoot if self.kind == "cue" else None,
                    overshoot_px=self.overshoot if self.kind == "disturbance" else None,
                    stabilization_ms=self.stable, other_active_ms=self.other_ms if self.single else None)


def _analyze_segment(rows, block, segment, series, events, commands, raw):
    state = dict.fromkeys(_HANDS, _ZERO)
    for h in _HANDS:
        commands[h].append([(None, _ZERO)])
        raw[h].append([])
    windows = {}
    stimulus = compensation = error = inside = None
    previous = rows[0][0]
    for t, batch in groupby(rows, key=lambda item: item[0]):
        for h, other in (("left", "right"), ("right", "left")):
            if h in windows and state[other] not in (None, _ZERO):
                windows[h].other_ms += t - previous
        previous = t
        for _, stream, row in batch:
            if stream == "raw":
                paths = raw[row["hand"]]
                point = _vector(row.get("raw_x"), row.get("raw_y"))
                if point is None:
                    paths.append([])
                else:
                    paths[-1].append((t, point))
            elif stream in ("stimulus", "physics"):
                if stream == "physics":
                    target = _vector(row.get("target_x"), row.get("target_y"))
                    obj = _vector(row.get("object_x"), row.get("object_y"))
                    error = (target[0] - obj[0], target[1] - obj[1]) if target and obj else None
                    inside = row.get("object_inside")
                    d = _vector(row.get("disturbance_x"), row.get("disturbance_y"))
                    compensation = _unit((-d[0], -d[1])) if d else None
                    key = row.get("disturbance_id")
                    if not key:  # После импульса возможен запоздалый ответ.
                        continue
                    kind, hands, direction = "disturbance", _HANDS, compensation
                else:
                    kind = row.get("kind")
                    hand = row.get("hand", "both")
                    hands = _HANDS if hand == "both" else (hand,)
                    direction = _unit(_vector(row.get("dx"), row.get("dy")))
                    key = (kind, row.get("index"), hand, direction)
                if key == stimulus:
                    continue
                events.extend(w.result(block, segment, t) for w in windows.values())
                stimulus, windows = key, {}
                if kind == "disturbance" or (kind == "cue" and direction):
                    windows = {h: _Response(kind, h, t, direction, len(hands) == 1) for h in hands}
            elif stream == "controls":
                hand = row["hand"]
                u = _vector(row.get("x"), row.get("y"))
                if u == state[hand]:
                    continue
                state[hand] = u
                if u is None:
                    commands[hand].append([])
                else:
                    commands[hand][-1].append((t, u))
                if hand in windows:
                    windows[hand].update(t, u, True, error, inside)

        if t != rows[0][0]:
            series[-1]["dt_ms"] = t - series[-1]["time_ms"]
        point = dict(time_ms=t, block_id=block, segment=segment, dt_ms=0.0)
        for h, u in state.items():
            goal = _unit(error)
            if h in windows:
                w = windows[h]
                w.update(t, u, False, error, inside)
                if w.kind == "cue":
                    goal = w.direction
            for name, value in _project(u, goal, compensation).items():
                point[f"{h}_{name}"] = value
        series.append(point)
    events.extend(w.result(block, segment, previous) for w in windows.values())


def _metrics(hand, series, events, commands, raw):
    samples = [((p[hand + "_x"], p[hand + "_y"]), p["dt_ms"])
               for p in series if p[hand + "_x"] is not None]
    activations = sum(u == _ZERO and v != _ZERO for path in commands
                      for (_, u), (_, v) in zip(path, path[1:]))
    active = sum(dt for u, dt in samples if u != _ZERO)
    effort = math.fsum(math.hypot(*u) * dt for u, dt in samples)
    metrics = dict(activations=activations, active_ms=active, effort_ms=effort,
                   mean_activation_ms=active / activations if activations else None,
                   **_moments(samples), **_dynamics(commands))
    # Внутри одной временной метки могли произойти и нажатие, и отпускание.
    peak = max((math.hypot(*u) for path in commands for _, u in path), default=None)
    metrics["max_magnitude"] = peak
    for name in ("goal", "compensation", "residual"):
        terms = [(p[hand + "_" + name], p["dt_ms"]) for p in series
                 if p[hand + "_" + name] is not None and p["dt_ms"] > 0]
        duration = sum(dt for _, dt in terms)
        metrics[name + "_mean"] = math.fsum(x * dt for x, dt in terms) / duration if duration else None
    measured = [(u, 1) for path in raw for _, u in path]
    metrics["raw_events"] = len(measured)
    for key, value in {**_moments(measured), **_dynamics(raw)}.items():
        metrics["raw_" + key] = value if measured else None
    windows = [e for e in events if e["hand"] == hand]
    metrics["stimuli"] = len(windows)
    metrics["responses"] = sum(w["reaction_ms"] is not None for w in windows)
    for key in ("reaction_ms", "stabilization_ms", "overshoot_deg", "overshoot_px"):
        metrics[key] = _mean(w[key] for w in windows)
    others = [w["other_active_ms"] for w in windows if w["other_active_ms"] is not None]
    metrics["other_active_ms"] = sum(others) if others else None
    return metrics


def analyze_motor(trial):
    """Плоские метрики left_*/right_*, состояния series и окна ответов events."""
    if trial["name"] not in ("posture", "equipment", "voluntary_movements", "carriage"):
        return {}
    series, events = [], []
    commands = {h: [] for h in _HANDS}
    raw = {h: [] for h in _HANDS}
    for number, (block, segment, rows) in enumerate(_segments(trial), 1):
        _analyze_segment(rows, block, segment if segment is not None else number,
                         series, events, commands, raw)
    metrics = {}
    for h in _HANDS:
        values = _metrics(h, series, events, commands[h], raw[h])
        metrics.update({h + "_" + k: v for k, v in values.items()})
    total = metrics["left_effort_ms"] + metrics["right_effort_ms"]
    for h in _HANDS:
        metrics[h + "_share_pct"] = 100 * metrics[h + "_effort_ms"] / total if total else None
    both = [p for p in series if p["left_magnitude"] and p["right_magnitude"]]
    metrics["simultaneous_ms"] = sum(p["dt_ms"] for p in both)
    metrics["cancellation_ms"] = sum(p["dt_ms"] for p in both
                                     if p["left_x"] * p["right_x"] + p["left_y"] * p["right_y"] < 0)
    notes = [
        "Ряд показывает удержание команд по времени приёма, не частоту опроса устройства.",
        "Остаток — геометрическое отклонение команды. По нему нельзя определить намерение или диагноз.",
    ]
    if trial.get("meta", {}).get("input") == "keyboard":
        notes.append("Клавиатура: только действия с клавишами, без физиологических выводов.")
    else:
        notes.append("raw_* рассчитаны по событиям до мёртвой зоны, без заполнения промежутков.")
    if trial["name"] == "carriage":
        notes.append("Заход за цель и стабилизация каретки зависят от обеих рук и физики поля.")
    return dict(metrics=metrics, series=series, events=events, notes=notes)
