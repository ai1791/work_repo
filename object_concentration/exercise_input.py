"""Событийный ввод двух рук и анализ команд без привязки к частоте кадров."""

import math
from collections import defaultdict
from dataclasses import dataclass


_HANDS = ("left", "right")
_ZERO = (0.0, 0.0)


class _Keyboard:
    def __init__(self, pg):
        self.pg = pg
        self.keys = ((pg.K_a, pg.K_d, pg.K_w, pg.K_s),
                     (pg.K_LEFT, pg.K_RIGHT, pg.K_UP, pg.K_DOWN))
        # Не зависим от текущей раскладки для физических клавиш WASD.
        self.scans = dict(zip((pg.KSCAN_A, pg.KSCAN_D, pg.KSCAN_W, pg.KSCAN_S), self.keys[0]))
        self.pressed = set()

    def handle(self, event):
        if event.type not in (self.pg.KEYDOWN, self.pg.KEYUP):
            return []
        key = self.scans.get(getattr(event, "scancode", None), event.key)
        for hand, keys in zip(_HANDS, self.keys):
            if key not in keys:
                continue
            if event.type == self.pg.KEYDOWN:
                if getattr(event, "repeat", False):
                    return []
                self.pressed.add(key)
            else:
                self.pressed.discard(key)
            left, right, up, down = (k in self.pressed for k in keys)
            x, y = right - left, down - up
            norm = math.hypot(x, y) or 1.0
            return [(hand, x / norm, y / norm)]
        return []

    def reset(self):
        self.pressed.clear()

    def close(self):
        self.reset()


class _Gamepad:
    def __init__(self, pg, axes, deadzone, sensitivity, invert):
        if (len(axes) != 4 or any(type(a) is not int or a < 0 for a in axes)
                or len(set(axes)) != 4 or len(invert) != 4):
            raise ValueError("Нужны четыре разные оси и четыре флага инверсии")
        if not 0 <= deadzone < 1 or not math.isfinite(sensitivity) or sensitivity <= 0:
            raise ValueError("Мёртвая зона должна быть в [0, 1), чувствительность — положительной")
        self.pg = pg
        self.axes = tuple(axes)
        self.invert = tuple(invert)
        self.deadzone = deadzone
        self.sensitivity = sensitivity
        self.reset()
        self.device = None
        try:
            pg.joystick.init()
            if not pg.joystick.get_count():
                raise RuntimeError("Геймпад не подключён")
            self.device = pg.joystick.Joystick(0)
            self.instance_id = self.device.get_instance_id()
            if max(axes) >= self.device.get_numaxes():
                self.close()
                raise ValueError("На геймпаде нет одной из указанных осей")
        except pg.error as exc:
            self.close()
            raise RuntimeError("Не удалось открыть геймпад") from exc

    def raw_events(self, event):
        if (event.type != self.pg.JOYAXISMOTION
                or getattr(event, "instance_id", None) != self.instance_id
                or event.axis not in self.axes):
            return []
        i = self.axes.index(event.axis)
        start = i - i % 2
        # handle хранит значения уже с инверсией. В журнале — система
        # координат устройства, до инверсии, радиальной зоны и усиления.
        xy = [-self.raw[j] if self.invert[j] else self.raw[j] for j in (start, start + 1)]
        xy[i % 2] = event.value
        return [{
            "hand": _HANDS[i // 2], "axis": "xy"[i % 2], "value": event.value,
            "raw_x": xy[0], "raw_y": xy[1], "device_ms": getattr(event, "timestamp", None),
        }]

    def handle(self, event):
        pg = self.pg
        # Индекс в списке может измениться при отключении другого устройства.
        ours = getattr(event, "instance_id", None) == self.instance_id
        try:
            connected = (self.device is not None and self.device.get_init()
                         and pg.joystick.get_init() and pg.joystick.get_count() > 0)
        except pg.error as exc:
            self.close()
            raise RuntimeError("Потеряна связь с геймпадом") from exc
        if not connected or (event.type == pg.JOYDEVICEREMOVED and ours):
            self.close()
            raise RuntimeError("Геймпад отключён")
        if event.type != pg.JOYAXISMOTION or not ours or event.axis not in self.axes:
            return []
        i = self.axes.index(event.axis)
        self.raw[i] = -event.value if self.invert[i] else event.value
        stick = i // 2
        x, y = self.raw[2 * stick:2 * stick + 2]
        radius = math.hypot(x, y)
        # Радиальная зона: непрерывный выход из нуля, угол стика сохраняется.
        if radius <= self.deadzone:
            return [(_HANDS[stick], *_ZERO)]
        level = (min(radius, 1.0) - self.deadzone) / (1 - self.deadzone)
        scale = min(1.0, level * self.sensitivity) / radius
        return [(_HANDS[stick], x * scale, y * scale)]

    def reset(self):
        self.raw = [0.0] * 4

    def close(self):
        if self.device is not None:
            try:
                self.device.quit()
            except self.pg.error:
                # При физическом отключении дескриптор уже может быть закрыт.
                pass
            self.device = None
        self.reset()


class Controls:
    """Адаптеры выдают кандидаты (рука, x, y); журнал получает только изменения.

    Controls("external", adapter=...) принимает адаптер с handle/reset/close
    и необязательным raw_events(event) для исходных событий по схеме геймпада.
    handle выдаёт тройки (hand, x, y) с длиной вектора до 1. Ввод обрабатывается
    по каждому событию Pygame, без опроса состояния в конце кадра.
    """

    def __init__(self, mode, axes=(0, 1, 2, 3), deadzone=0.15, sensitivity=1.0,
                 invert=(False, False, False, False), *, adapter=None):
        import pygame  # Для анализа записанной сессии Pygame не нужен.

        self.pg = pygame
        if mode == "external" and adapter is not None:
            self.adapter = adapter
        elif mode == "keyboard":
            self.adapter = _Keyboard(pygame)
        elif mode == "joystick":
            self.adapter = _Gamepad(pygame, axes, deadzone, sensitivity, invert)
        else:
            raise ValueError(f"Неизвестный режим ввода: {mode}")
        self.state = dict.fromkeys(_HANDS, _ZERO)

    def raw_axes(self):
        """Последние оси стиков до мёртвой зоны. У клавиатуры измерений нет."""
        raw = getattr(self.adapter, "raw", None)
        if not raw or len(raw) < 4:
            return dict.fromkeys(("left_raw_x", "left_raw_y", "right_raw_x", "right_raw_y"))
        return dict(left_raw_x=raw[0], left_raw_y=raw[1], right_raw_x=raw[2], right_raw_y=raw[3])

    def raw_events(self, event):
        """Вызывать перед handle того же события; состояние не меняется.

        Одна изменившаяся ось — одна строка, даже внутри мёртвой зоны. Вторая
        компонента — последнее состояние (после reset исходно 0), не новый
        отсчёт. device_ms — метка события SDL, если есть, не время измерения
        датчиком. Время приёма добавляет регистратор. У клавиатуры строк нет.
        """
        read = getattr(self.adapter, "raw_events", None)
        return read(event) if read is not None else []

    def handle(self, event):
        if event.type == self.pg.WINDOWFOCUSLOST:
            releases = [(h, *_ZERO) for h in _HANDS if self.state[h] != _ZERO]
            self.reset()
            return releases
        changes = []
        for hand, x, y in self.adapter.handle(event):
            if self.state[hand] != (x, y):
                self.state[hand] = (x, y)
                changes.append((hand, x, y))
        return changes

    def reset(self):
        self.adapter.reset()
        self.state = dict.fromkeys(_HANDS, _ZERO)

    def close(self):
        self.adapter.close()
        self.state = dict.fromkeys(_HANDS, _ZERO)


def _directions(x, y, physics):
    """Знаки проекций: строго против возмущения и строго в сторону цели."""
    opposes = x * physics["disturbance_x"] + y * physics["disturbance_y"] < 0
    toward = (x * (physics["target_x"] - physics["object_x"])
              + y * (physics["target_y"] - physics["object_y"])) > 0
    return opposes, toward


def control_row(hand, x, y, previous, received_ms, applied_ms, physics):
    """Строка изменения команды. Метку времени и блок добавляет координатор."""
    if (x, y) == _ZERO:
        event = "release"
    elif tuple(previous) == _ZERO:
        event = "press"
    else:
        event = "change"
    opposes, toward = _directions(x, y, physics)
    return {
        "hand": hand, "x": x, "y": y, "input_event": event,
        "input_received_time_ms": received_ms, "input_applied_time_ms": applied_ms,
        "input_latency_ms": applied_ms - received_ms,
        "opposes": opposes, "toward_target": toward,
    }


@dataclass
class _Totals:
    activations: int = 0
    active_ms: float = 0.0
    effort_ms: float = 0.0
    useful_ms: float = 0.0
    reaction_sum: float = 0.0
    reactions: int = 0

    def result(self, total_effort):
        return {
            "activations": self.activations,
            "active_ms": self.active_ms,
            "mean_activation_ms": self.active_ms / self.activations if self.activations else 0.0,
            "effort_ms": self.effort_ms,
            "share_pct": 100 * self.effort_ms / total_effort if total_effort else 0.0,
            "useful_pct": 100 * self.useful_ms / self.active_ms if self.active_ms else 0.0,
            "reaction_ms": self.reaction_sum / self.reactions if self.reactions else None,
        }


def hand_metrics(physics, controls):
    """Интегрирование кусочно-постоянных состояний на [t_i, t_{i+1}).

    Границы — все кадры физики и все моменты получения команд, не применения.
    Активация — переход из нуля; среднее = активное время / число активаций.
    effort_ms = Σ |u_руки| Δt до сложения рук, в эквивалентных миллисекундах
    полной команды (не сила). Доля = 100 × effort_ms / сумму по обеим рукам.
    Полезность — процент активного времени с положительной проекцией на
    направление к цели ИЛИ отрицательной на возмущение. Совместная работа —
    обе руки активны; компенсация — их скалярное произведение < 0.

    Реакция — среднее время от начала нового ненулевого disturbance_id до
    первой новой полезной команды этой руки. Удержание, дубликаты и отпускание
    не считаются. Окно закрывается следующим возмущением или концом блока;
    пропуски не входят в среднее, без ответов возвращается None.
    """
    blocks = defaultdict(list)
    ends = {}
    for row in physics:
        block = row["block_id"]
        blocks[block].append(row)
        ends[block] = max(ends.get(block, row["time_ms"]), row["time_ms"])
    for row in controls:
        block = row["block_id"]
        if block not in ends or row["time_ms"] <= ends[block]:
            blocks[block].append(row)

    totals = {h: _Totals() for h in _HANDS}
    simultaneous = cancellation = 0.0
    for rows in blocks.values():
        # При равных метках сначала обновляем физику, затем в исходном порядке
        # обрабатываем все команды, включая короткую пару нажатие–отпускание.
        rows.sort(key=lambda row: row["time_ms"])
        state = dict.fromkeys(_HANDS, _ZERO)
        pending = {}
        disturbance_id = 0
        frame = None
        last = rows[0]["time_ms"]
        for row in rows:
            now = row["time_ms"]
            dt = now - last
            last = now
            if dt:
                for h, vector in state.items():
                    if vector != _ZERO:
                        totals[h].active_ms += dt
                        totals[h].effort_ms += math.hypot(*vector) * dt
                        if frame and any(_directions(*vector, frame)):
                            totals[h].useful_ms += dt
                left, right = state["left"], state["right"]
                if left != _ZERO and right != _ZERO:
                    simultaneous += dt
                    if left[0] * right[0] + left[1] * right[1] < 0:
                        cancellation += dt

            if "hand" not in row:
                frame = row
                if frame["disturbance_id"] and frame["disturbance_id"] != disturbance_id:
                    pending = dict.fromkeys(_HANDS, now)
                disturbance_id = frame["disturbance_id"]
                continue

            hand = row["hand"]
            vector = row["x"], row["y"]
            previous = state[hand]
            state[hand] = vector
            if vector == _ZERO or vector == previous:
                continue
            if previous == _ZERO:
                totals[hand].activations += 1
            if hand in pending and any(_directions(*vector, frame)):
                totals[hand].reaction_sum += now - pending.pop(hand)
                totals[hand].reactions += 1

    total_effort = sum(t.effort_ms for t in totals.values())
    return {
        **{h: t.result(total_effort) for h, t in totals.items()},
        "simultaneous_ms": simultaneous,
        "cancellation_ms": cancellation,
    }
