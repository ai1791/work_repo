"""Связь остаточной активности рук и взгляда. Это не диагноз и не тремор.

Остаток команды — геометрическая компонента, не доказанное непроизвольное
движение. Скорость, задержка и рывки взгляда считаются одинаково для всех
записей. Группа участника в расчёт не входит.
"""

from __future__ import annotations

from bisect import bisect_right
from math import hypot, isfinite
from statistics import fmean, median


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _last(rows, times, time, block):
    index = bisect_right(times, time) - 1
    while index >= 0:
        row = rows[index]
        if row.get("block_id") == block:
            return row
        index -= 1
    return None


def analyze_coupling(trial, motor=None, spectra=None):
    """Ряды для графиков и показатели проверки гипотезы о скорости взгляда."""
    gaze = trial.get("gaze") or []
    physics = trial.get("display") or trial.get("physics") or []
    stimulus = trial.get("stimulus") or []
    motor_rows = (motor or {}).get("series") or []
    notes = [
        "Остаточная активность рук отделена от команд к цели. Это не измерение тремора.",
        "Программа не определяет болезнь Паркинсона по взгляду. Скорость, задержка "
        "и доля рывков сравниваются между группами только после расчёта признаков.",
        "Веб-камера ограничивает разрешение задержки одним кадром и не выделяет микросаккады.",
    ]
    if not gaze:
        return dict(metrics={}, series=[], events=[], notes=notes + ["Нет записей взгляда."],
                    spectra={}, stops=[])

    phys_t = [r["time_ms"] for r in physics]
    stim_t = [r["time_ms"] for r in stimulus]
    motor_t = [r["time_ms"] for r in motor_rows]
    series, stops = [], []
    speeds, deltas, residuals, jerky = [], [], [], 0
    valid = 0
    stop = None
    config = trial.get("meta", {}).get("analysis", {})
    slow = float(config.get("fixation_speed_px_s", 1000))
    fast = float(config.get("fast_speed_px_s", 2000))
    min_stop = float(config.get("fixation_min_ms", 100))

    for row in gaze:
        time, block = row["time_ms"], row.get("block_id")
        gx, gy = _num(row.get("gaze_x")), _num(row.get("gaze_y"))
        ok = bool(row.get("gaze_valid")) and not row.get("blink") and gx is not None and gy is not None
        target = _last(physics, phys_t, time, block) if physics else _last(stimulus, stim_t, time, block)
        ox = _num((target or {}).get("object_x", (target or {}).get("x")))
        oy = _num((target or {}).get("object_y", (target or {}).get("y")))
        hands = _last(motor_rows, motor_t, time, block) or {}
        left = _num(hands.get("left_residual"))
        right = _num(hands.get("right_residual"))
        residual = None if left is None and right is None else hypot(left or 0, right or 0)
        speed = _num(row.get("gaze_speed_px_s"))
        delta = hypot(gx - ox, gy - oy) if ok and ox is not None and oy is not None else None
        controlling = any(_num(hands.get(h + "_magnitude")) for h in ("left", "right"))
        point = dict(time_ms=time, block_id=block, segment=row.get("segment"),
                     gaze_speed_px_s=speed if ok else None, gaze_delta_px=delta,
                     left_residual=left, right_residual=right, residual=residual,
                     controlling=controlling, stopped=False)
        if ok:
            valid += 1
            if speed is not None:
                speeds.append(speed)
                jerky += int(speed >= fast or row.get("fast_shift") is True)
            if delta is not None:
                deltas.append(delta)
            if residual is not None:
                residuals.append(residual)
            stopped = speed is not None and speed < slow
            point["stopped"] = stopped
            if stopped:
                if stop is None:
                    stop = dict(event="gaze_stop", time_ms=time, block_id=block, end_ms=time)
                else:
                    stop["end_ms"] = time
            elif stop is not None:
                stop["duration_ms"] = stop["end_ms"] - stop["time_ms"]
                if stop["duration_ms"] >= min_stop:
                    stops.append(stop)
                stop = None
        elif stop is not None:
            stop["duration_ms"] = stop["end_ms"] - stop["time_ms"]
            if stop["duration_ms"] >= min_stop:
                stops.append(stop)
            stop = None
        series.append(point)
    if stop is not None:
        stop["duration_ms"] = stop["end_ms"] - stop["time_ms"]
        if stop["duration_ms"] >= min_stop:
            stops.append(stop)

    reactions = []
    starts = [e["time_ms"] for e in trial.get("events") or []
              if e.get("event") in ("disturbance_start", "cue") or e.get("kind") == "cue"]
    if not starts:
        starts = [r["time_ms"] for r in stimulus if r.get("kind") in ("cue", "pursuit")]
    width = _num(trial.get("meta", {}).get("width")) or 1
    shift = max(8.0, 0.01 * width)
    for start in starts:
        before = [p for p in series if p["block_id"] and start - 200 <= p["time_ms"] < start
                  and p["gaze_delta_px"] is not None]
        baseline = median([p["gaze_delta_px"] for p in before]) if before else None
        after = next((p for p in series if p["time_ms"] >= start and p["gaze_speed_px_s"] is not None
                      and (p["gaze_speed_px_s"] >= slow or
                           (baseline is not None and p["gaze_delta_px"] is not None
                            and abs(p["gaze_delta_px"] - baseline) >= shift))), None)
        if after is not None:
            reactions.append(after["time_ms"] - start)

    paired = [(p["residual"], p["gaze_delta_px"]) for p in series
              if p["residual"] is not None and p["gaze_delta_px"] is not None]
    corr = None
    if len(paired) >= 8:
        xs, ys = zip(*paired)
        mx, my = fmean(xs), fmean(ys)
        num = sum((x - mx) * (y - my) for x, y in paired)
        den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
        corr = num / den if den else None

    signals = (spectra or {}).get("signals") or {}
    chosen = {}
    for key in ("gaze_x", "gaze_y", "left_residual", "right_residual",
                "left_raw_x", "right_raw_x"):
        if key in signals:
            chosen[key] = {k: signals[key].get(k) for k in
                           ("frequency_hz", "power", "fft", "dominant_hz", "amplitude", "quality")}

    metrics = dict(
        samples=len(gaze), valid_samples=valid or None,
        mean_gaze_speed_px_s=fmean(speeds) if speeds else None,
        median_gaze_speed_px_s=median(speeds) if speeds else None,
        jerky_pct=100 * jerky / len(speeds) if speeds else None,
        mean_delta_px=fmean(deltas) if deltas else None,
        median_delta_px=median(deltas) if deltas else None,
        mean_residual=fmean(residuals) if residuals else None,
        residual_delta_corr=corr,
        gaze_reaction_ms=fmean(reactions) if reactions else None,
        reactions=len(reactions) or None,
        stops=len(stops) or None,
        mean_stop_ms=fmean(s["duration_ms"] for s in stops) if stops else None,
        max_stop_ms=max((s["duration_ms"] for s in stops), default=None),
    )
    return dict(metrics=metrics, series=series, events=stops, notes=notes,
                spectra=chosen, stops=stops)
