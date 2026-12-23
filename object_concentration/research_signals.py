"""Технические сигналы и воспроизводимый сценарий без групп и диагнозов."""

from __future__ import annotations

import math
import random

import numpy as np

from .exercise import demo
from .research_trials import stimulus_at


def signal(kind, *, seed=1, rate=120, duration=12, frequency=None, amplitude=1.0,
           delay_ms=0, noise=0):
    """Частоты теста выбираются из разрешимых бинов сетки, независимо от клиники."""
    if not all(math.isfinite(n) for n in (rate, duration, amplitude, delay_ms, noise)):
        raise ValueError("Параметры сигнала должны быть конечными")
    if min(rate, duration, amplitude) <= 0 or noise < 0 or not 256 <= rate * duration <= 100000:
        raise ValueError("Нужны положительные параметры и 256–100000 отсчётов")
    rng = np.random.default_rng(seed)
    n = round(rate * duration)
    f = float(rng.integers(max(6, n // 24), n // 3)) * rate / n if frequency is None else frequency
    if not 0 < f < rate / 2:
        raise ValueError("Частота должна быть положительна и ниже частоты Найквиста")
    t = np.arange(n) / rate
    if kind == "irregular":
        t[1:] += rng.uniform(-.24, .24, n - 1) / rate
    u = t - delay_ms / 1000
    phase = 2 * np.pi * f * u
    wave = np.sin(phase)
    if kind == "constant":
        wave = np.ones(n)
    elif kind == "linear":
        wave = u / duration
    elif kind == "noise":
        wave = rng.normal(size=n)
    elif kind == "drift":
        wave = np.cumsum(rng.normal(size=n)) / np.sqrt(n)
    elif kind == "multiple":
        wave += .65 * np.sin(phase * .61)
    elif kind == "chirp":
        wave = np.sin(phase * (.3 + .35 * u / duration))
    elif kind == "am":
        wave *= .55 + .45 * np.cos(4 * np.pi * u / duration)
    elif kind == "actions":
        wave = np.interp(u, np.linspace(0, duration, 32), rng.uniform(-1, 1, 32))
    elif kind == "head":
        wave = np.cumsum(rng.normal(size=n)) / np.sqrt(n) + wave
    elif kind == "gaps":
        wave[n // 4:n // 3] = np.nan
        wave[n // 2:n // 2 + max(1, round(.12 * rate))] = np.nan
    elif kind not in ("sine", "irregular"):
        raise ValueError(f"Неизвестный тип сигнала: {kind}")
    return t * 1000, amplitude * wave + rng.normal(0, noise, n), f


def validate(args):
    from .research_pursuit import estimate_lag
    from .research_spectra import spectrum

    options = dict(seed=args.seed, rate=args.rate, duration=args.seconds,
                   frequency=args.frequency, amplitude=args.amplitude)
    checks = {}
    for kind in ("constant", "linear", "noise", "drift", "sine", "multiple", "chirp",
                 "am", "actions", "head", "gaps", "irregular"):
        t, x, f = signal(kind, **options)
        result = spectrum(t, x)
        checks[kind] = {k: result.get(k) for k in ("quality", "dominant_hz", "amplitude")}
        if kind in ("sine", "irregular", "gaps"):
            peak, amp = result["dominant_hz"], result["amplitude"]
            checks[kind].update(expected_hz=f, expected_amplitude=args.amplitude,
                                error_hz=None if peak is None else abs(peak - f),
                                amplitude_error=None if amp is None else abs(amp - args.amplitude))
    t, target, _ = signal("actions", **options)
    _, delayed, _ = signal("actions", delay_ms=args.delay_ms, **options)
    lag = estimate_lag(t, target, delayed)
    checks["delay"] = dict(expected_ms=args.delay_ms, lag_ms=lag,
                           error_ms=None if lag is None else abs(lag - args.delay_ms))
    checks["short"] = spectrum(t[:4], target[:4])["quality"]
    noisy, false_positives = [], 0
    for i in range(20):
        params = dict(options, seed=args.seed + i)
        t, x, f = signal("sine", noise=args.noise, **params)
        peak = spectrum(t, x)["dominant_hz"]
        if peak is not None:
            noisy.append(abs(f - peak))
        _, noise, _ = signal("noise", **params)
        false_positives += int(spectrum(t, noise)["dominant_hz"] is not None)
    checks["noise_test"] = dict(trials=20, false_positives=false_positives,
                                noise_sd=args.noise, detected=len(noisy),
                                median_error_hz=float(np.median(noisy)) if noisy else None)
    return checks


def simulate(specs, meta, recorder):
    """Все визиты используют один генератор, параметризация только по seed и пробе."""
    if specs[0]["name"] == "carriage":
        demo(meta, recorder)
        return
    offset = 0
    for spec in specs:
        block = spec["block_id"]
        rng = random.Random(meta["seed"] + block)
        length, kind = spec["duration_ms"], spec["kind"]

        def emit(stream, t, **row):
            recorder.add(stream, dict(time_ms=offset + t, block_id=block, segment=block, **row))

        emit("events", 0, event="block_start", detail=spec["name"])
        last = None
        hands = dict.fromkeys(("left", "right"), (0., 0.))
        raw_now = dict.fromkeys(("left_raw_x", "left_raw_y", "right_raw_x", "right_raw_y"))
        circles = 0
        for frame in range(math.ceil(length * 60 / 1000)):
            t = frame * 1000 / 60
            state = stimulus_at(spec, t, meta)
            if last != state:
                emit("stimulus", t, **state)
                circles += int(state.get("shape") == "circle")
                last = state
            if kind in ("cue", "posture", "equipment"):
                for hand, previous in hands.items():
                    active = (kind == "cue" and state["hand"] in (hand, "both")
                              and .15 <= (t % spec["cue_interval_ms"]) / spec["cue_interval_ms"] < .60)
                    x, y = (state["dx"], state["dy"]) if active else (0., 0.)
                    if meta["input"] == "joystick":
                        noise = .002 if kind == "equipment" else .015
                        rx, ry = (max(-1, min(1, v + rng.gauss(0, noise))) for v in (x, y))
                        raw_now[hand + "_raw_x"], raw_now[hand + "_raw_y"] = rx, ry
                        for axis, value in (("x", rx), ("y", ry)):
                            emit("raw", t, hand=hand, axis=axis, value=value, raw_x=rx, raw_y=ry)
                    if previous != (x, y):
                        emit("controls", t, hand=hand, x=x, y=y,
                             input_event="press" if active else "release",
                             input_received_time_ms=offset + t, input_applied_time_ms=offset + t,
                             input_latency_ms=0.)
                        hands[hand] = (x, y)
            if kind != "rest" and meta["tracker"] != "none":
                delayed = stimulus_at(spec, max(0, t - 130), meta) if kind == "pursuit" else state
                x = delayed.get("x")
                y = delayed.get("y")
                if x is None:
                    x, y = meta["width"] / 2, meta["height"] / 2
                head = .002 * math.sin(2 * math.pi * t / length)
                x += rng.gauss(0, 3) + head * meta["width"]
                y += rng.gauss(0, 3)
                if .5 < t / length < .58:
                    x = .95 * meta["width"]
                blink = .72 < t / length < .72 + min(.02, 120 / length)
                from time import time_ns
                from .exercise_storage import observation_row
                sample = dict(processed_ms=offset + t + 10, blink=blink, wall_ns=time_ns(),
                              gaze_valid=not blink, frame_ok=True, gaze_x=None if blink else x,
                              gaze_y=None if blink else y, head_x=.5 + head, head_y=.5,
                              segment=block)
                emit("gaze", t, **{k: v for k, v in sample.items() if k != "segment"})
                observed = observation_row(
                    sample, object_xy=(state.get("x"), state.get("y")),
                    target_xy=(state.get("x"), state.get("y")), hands=hands, raw=raw_now)
                observed.pop("segment", None)
                emit("observation", t, **observed)
        emit("events", length, event="block_end", detail=spec["name"])
        if kind == "shape":
            emit("events", length, event="response", detail=str(max(0, circles + rng.choice((-1, 0, 1)))))
        offset += length
