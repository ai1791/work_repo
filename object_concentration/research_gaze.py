"""Фиксация, качество записи взгляда и кандидаты быстрых событий.

Веб-камера и MediaPipe дают координаты экрана с шумом калибровки и движения
головы. Их отклонения не называем тремором и не считаем микросаккадами.
Кандидаты событий ищем только во внешней бинокулярной записи, у которой
хватает частоты, длительности и отношения сигнала к шуму. Диагнозов нет,
пороги только технические и перечислены в THRESHOLDS.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

# Технические пороги. Это не частоты и не амплитуды заболеваний.
THRESHOLDS = {
    "gap_ms": 150.0,
    "fixation_gap_ms": 80.0,
    "min_fixation_ms": 250.0,
    "min_fixation_samples": 8,
    "bcea_probability": 0.68,
    "min_valid_pct": 70.0,
    "min_rate_hz": 120.0,
    "min_duration_ms": 500.0,
    "max_missing_run_ms": 80.0,
    "max_head_shift": 0.04,
    "max_noise_px": 12.0,
    "min_repeat_windows": 2,
    "lambda_velocity": 6.0,
    "min_event_ms": 6.0,
    "max_event_ms": 80.0,
    "min_event_samples": 3,
    "microsaccade_max_deg": 1.5,
    "microsaccade_max_px": 40.0,
    "swj_pause_min_ms": 40.0,
    "swj_pause_max_ms": 400.0,
    "swj_return_ratio": 0.6,
    "oscillation_min_reversals": 4,
    "oscillation_max_px": 25.0,
    "drift_min_px": 4.0,
}

_NOTES = (
    "Измерения описывают записанные координаты, а не клиническое состояние.",
    "Веб-камера не отделяет микродвижения глаза от шума, моргания и сдвига головы.",
    "Кандидаты событий не являются диагнозом и не используют пороги заболеваний.",
    "Разрывы, паузы и непригодные отсчёты не интерполируются; сетка времени фактическая.",
)


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _median(values):
    data = [v for v in values if v is not None and math.isfinite(v)]
    if not data:
        return None
    data.sort()
    mid = len(data) // 2
    if len(data) % 2:
        return float(data[mid])
    return float(0.5 * (data[mid - 1] + data[mid]))


def _mad(values):
    center = _median(values)
    if center is None:
        return None
    return _median([abs(v - center) for v in values if v is not None and math.isfinite(v)])


def _mean(values):
    data = [v for v in values if v is not None and math.isfinite(v)]
    if not data:
        return None
    return float(sum(data) / len(data))


def _sd(values):
    data = [v for v in values if v is not None and math.isfinite(v)]
    if len(data) < 2:
        return None
    mean = sum(data) / len(data)
    return math.sqrt(sum((v - mean) ** 2 for v in data) / (len(data) - 1))


def _rms(values):
    data = [v for v in values if v is not None and math.isfinite(v)]
    if not data:
        return None
    return math.sqrt(sum(v * v for v in data) / len(data))


def _gap(meta):
    analysis = meta.get("analysis") if isinstance(meta.get("analysis"), dict) else {}
    gap = _num(analysis.get("gaze_gap_ms"))
    return gap if gap and gap > 0 else THRESHOLDS["gap_ms"]


def _point(row):
    x, y = _num(row.get("gaze_x")), _num(row.get("gaze_y"))
    if x is None or y is None:
        return None
    if not row.get("gaze_valid") or row.get("blink"):
        return None
    return x, y


def _runs(rows, gap):
    """Непрерывные пригодные куски. Смена блока, пауза и разрыв рвут ряд."""
    run = []
    key = None
    for row in rows:
        time = _num(row.get("time_ms"))
        point = _point(row)
        current = row.get("block_id"), row.get("segment")
        if time is None or point is None:
            if len(run) >= 2:
                yield key, run
            run, key = [], None
            continue
        if run and (current != key or not 0 < time - run[-1][0] <= gap):
            if len(run) >= 2:
                yield key, run
            run = []
        key = current
        run.append((time, point[0], point[1], row))
    if len(run) >= 2:
        yield key, run


def _target_at(stimulus, time, block):
    chosen = None
    for item in stimulus:
        if item.get("block_id") != block or item.get("kind") not in ("fixation", "rest"):
            continue
        stamp = _num(item.get("time_ms"))
        if stamp is None or stamp > time:
            continue
        if chosen is None or stamp >= _num(chosen.get("time_ms")):
            chosen = item
    if chosen is None:
        return None
    x, y = _num(chosen.get("x")), _num(chosen.get("y"))
    if x is None or y is None:
        return None
    return x, y


def _geometry(meta):
    equipment = meta.get("equipment") if isinstance(meta.get("equipment"), dict) else {}
    analysis = meta.get("analysis") if isinstance(meta.get("analysis"), dict) else {}
    source = {**analysis, **equipment}
    keys = ("screen_width_px", "screen_height_px", "screen_width_mm",
            "screen_height_mm", "viewing_distance_mm")
    values = [_num(source.get(key)) for key in keys]
    if any(v is None or v <= 0 for v in values):
        width, height = _num(meta.get("width")), _num(meta.get("height"))
        if width and height:
            values = [width, height, None, None, None]
        else:
            return None
    return dict(zip(keys, values))


def _deg(dx, dy, geometry):
    if geometry is None or geometry.get("screen_width_mm") is None:
        return None
    mx = dx * geometry["screen_width_mm"] / geometry["screen_width_px"]
    my = dy * geometry["screen_height_mm"] / geometry["screen_height_px"]
    distance = geometry["viewing_distance_mm"]
    return math.degrees(math.atan2(math.hypot(mx, my), distance))


def _bcea(xs, ys):
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    cov = np.cov(x, y, ddof=1)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return None
    det = float(cov[0, 0] * cov[1, 1] - cov[0, 1] ** 2)
    if det < 0:
        return None
    k = -math.log(1.0 - THRESHOLDS["bcea_probability"])
    return float(2.0 * k * math.pi * math.sqrt(det))


def _dispersion(xs, ys):
    if len(xs) < 2:
        return None
    return float((max(xs) - min(xs)) + (max(ys) - min(ys)))


def _quality(rows, runs, meta):
    total = len(rows)
    valid = [row for row in rows if _point(row) is not None]
    frames = [row for row in rows if row.get("frame_ok") is not False]
    blinks = [row for row in rows if row.get("blink")]
    times = [_num(row.get("time_ms")) for row in rows]
    times = [t for t in times if t is not None]
    intervals = [b - a for a, b in zip(times, times[1:]) if b > a]
    rate = None
    if intervals:
        median_dt = _median(intervals)
        if median_dt and median_dt > 0:
            rate = 1000.0 / median_dt
    duration = (times[-1] - times[0]) if len(times) >= 2 else None
    missing_run = 0.0
    current = None
    for row in rows:
        time = _num(row.get("time_ms"))
        if time is None:
            continue
        if _point(row) is None:
            if current is None:
                current = time
            missing_run = max(missing_run, time - current)
        else:
            current = None
    head = []
    for row in rows:
        hx, hy = _num(row.get("head_x")), _num(row.get("head_y"))
        if hx is not None and hy is not None:
            head.append((hx, hy))
    head_shift = None
    if len(head) >= 2:
        cx = _median([p[0] for p in head])
        cy = _median([p[1] for p in head])
        head_shift = max(math.hypot(p[0] - cx, p[1] - cy) for p in head)
    steps = []
    for _, run in runs:
        for a, b in zip(run, run[1:]):
            steps.append(math.hypot(b[1] - a[1], b[2] - a[2]))
    noise = _mad(steps)
    windows = []
    span = THRESHOLDS["min_fixation_ms"]
    for _, run in runs:
        start = run[0][0]
        chunk = []
        for point in run:
            if point[0] - start >= span and len(chunk) >= 2:
                windows.append((_median([p[1] for p in chunk]), _median([p[2] for p in chunk])))
                chunk, start = [], point[0]
            chunk.append(point)
        if chunk and chunk[-1][0] - chunk[0][0] >= span:
            windows.append((_median([p[1] for p in chunk]), _median([p[2] for p in chunk])))
    repeat = None
    if len(windows) >= 2:
        repeat = max(math.hypot(a[0] - b[0], a[1] - b[1])
                     for i, a in enumerate(windows) for b in windows[i + 1:])
    valid_pct = (100.0 * len(valid) / total) if total else None
    return {
        "samples": total,
        "real_frames": len(frames) if any("frame_ok" in row for row in rows) else None,
        "valid_samples": len(valid),
        "valid_pct": valid_pct,
        "blink_pct": (100.0 * len(blinks) / total) if total else None,
        "missing_samples": total - len(valid),
        "longest_missing_ms": missing_run if total else None,
        "duration_ms": duration,
        "median_interval_ms": _median(intervals),
        "interval_mad_ms": _mad(intervals),
        "rate_hz": rate,
        "head_shift": head_shift,
        "noise_step_px": noise,
        "repeat_shift_px": repeat,
        "repeat_windows": len(windows),
        "tracker": meta.get("tracker"),
    }


def _fixation_metrics(run, target, geometry, gap):
    times = [p[0] for p in run]
    xs = [p[1] for p in run]
    ys = [p[2] for p in run]
    cx, cy = _median(xs), _median(ys)
    dx = [x - cx for x in xs]
    dy = [y - cy for y in ys]
    errors = [math.hypot(x - target[0], y - target[1]) for x, y in zip(xs, ys)] if target else None
    steps = []
    length = 0.0
    for a, b in zip(run, run[1:]):
        dt = b[0] - a[0]
        if not 0 < dt <= gap:
            continue
        step = math.hypot(b[1] - a[1], b[2] - a[2])
        steps.append(step)
        length += step
    duration = times[-1] - times[0]
    drift_x = drift_y = None
    if duration > 0 and len(run) >= 3:
        t = np.asarray(times, dtype=np.float64)
        t = t - t[0]
        drift_x = float(np.polyfit(t, xs, 1)[0] * duration)
        drift_y = float(np.polyfit(t, ys, 1)[0] * duration)
    radius = None
    spread = _mad([math.hypot(x, y) for x, y in zip(dx, dy)])
    if spread is not None:
        radius = max(3.0 * 1.4826 * spread, 1.0)
    exits = recoveries = 0
    outside = False
    exit_at = None
    recovery_ms = []
    if radius is not None and target is not None:
        for time, x, y, _ in run:
            far = math.hypot(x - target[0], y - target[1]) > radius
            if far and not outside:
                exits += 1
                outside = True
                exit_at = time
            elif not far and outside:
                recoveries += 1
                outside = False
                if exit_at is not None:
                    recovery_ms.append(time - exit_at)
    return {
        "samples": len(run),
        "duration_ms": duration,
        "mean_error_px": _mean(errors or []),
        "sd_x_px": _sd(xs),
        "sd_y_px": _sd(ys),
        "mad_x_px": _mad(xs),
        "mad_y_px": _mad(ys),
        "rms_px": _rms([math.hypot(x, y) for x, y in zip(dx, dy)]),
        "rms_s2s_px": _rms(steps),
        "dispersion_px": _dispersion(xs, ys),
        "bcea_px2": _bcea(xs, ys),
        "path_px": length if steps else None,
        "drift_px": None if drift_x is None else math.hypot(drift_x, drift_y),
        "drift_x_px": drift_x,
        "drift_y_px": drift_y,
        "exit_count": exits if target is not None and radius is not None else None,
        "recovery_count": recoveries if target is not None and radius is not None else None,
        "recovery_ms": _median(recovery_ms),
        "center_x": cx,
        "center_y": cy,
        "target_x": None if target is None else target[0],
        "target_y": None if target is None else target[1],
        "exit_radius_px": radius,
    }


def _suitability(quality, meta, binocular):
    reasons = []
    tracker = meta.get("tracker")
    if tracker not in ("external",):
        reasons.append("источник не внешний бинокулярный трекер")
    if not binocular:
        reasons.append("нет раздельных координат двух глаз")
    if quality.get("valid_pct") is None or quality["valid_pct"] < THRESHOLDS["min_valid_pct"]:
        reasons.append("мало пригодных отсчётов")
    if quality.get("rate_hz") is None or quality["rate_hz"] < THRESHOLDS["min_rate_hz"]:
        reasons.append("частота ниже технического минимума для быстрых событий")
    if quality.get("duration_ms") is None or quality["duration_ms"] < THRESHOLDS["min_duration_ms"]:
        reasons.append("запись короче технического минимума")
    if (quality.get("longest_missing_ms") or 0) > THRESHOLDS["max_missing_run_ms"]:
        reasons.append("длинный пропуск без интерполяции")
    if quality.get("head_shift") is None and not meta.get("equipment", {}).get("head_stabilized"):
        reasons.append("нет контроля положения головы")
    elif quality.get("head_shift") is not None and quality["head_shift"] > THRESHOLDS["max_head_shift"]:
        reasons.append("заметное смещение головы")
    if quality.get("noise_step_px") is not None and quality["noise_step_px"] > THRESHOLDS["max_noise_px"]:
        reasons.append("шаг между отсчётами слишком шумный")
    if (quality.get("repeat_windows") or 0) < THRESHOLDS["min_repeat_windows"]:
        reasons.append("нет повторных окон для проверки устойчивости")
    return {
        "suitable": not reasons,
        "reasons": reasons,
        "thresholds": dict(THRESHOLDS),
        "binocular": binocular,
    }


def _has_binocular(rows):
    paired = sum(not row.get("blink") and all(_eye_point(row, side) is not None
                                             for side in ("left", "right")) for row in rows)
    return paired >= THRESHOLDS["min_event_samples"] and 100 * paired >= THRESHOLDS["min_valid_pct"] * len(rows)


def _eye_point(row, side):
    if row.get(side + "_valid") is False:
        return None
    x = _num(row.get(side + "_gaze_x", row.get(side + "_x")))
    y = _num(row.get(side + "_gaze_y", row.get(side + "_y")))
    if x is None or y is None:
        return None
    return x, y


def _binocular_runs(rows, gap):
    run = []
    key = None
    for row in rows:
        time = _num(row.get("time_ms"))
        left, right = _eye_point(row, "left"), _eye_point(row, "right")
        current = row.get("block_id"), row.get("segment")
        if time is None or left is None or right is None or row.get("blink"):
            if len(run) >= THRESHOLDS["min_event_samples"]:
                yield key, run
            run, key = [], None
            continue
        if run and (current != key or not 0 < time - run[-1][0] <= gap):
            if len(run) >= THRESHOLDS["min_event_samples"]:
                yield key, run
            run = []
        key = current
        run.append((time, left, right, row))
    if len(run) >= THRESHOLDS["min_event_samples"]:
        yield key, run


def _velocity(run):
    speeds = []
    for a, b in zip(run, run[1:]):
        dt = (b[0] - a[0]) / 1000.0
        if dt <= 0:
            speeds.append(None)
            continue
        lx = (b[1][0] - a[1][0]) / dt
        ly = (b[1][1] - a[1][1]) / dt
        rx = (b[2][0] - a[2][0]) / dt
        ry = (b[2][1] - a[2][1]) / dt
        speeds.append(0.5 * (math.hypot(lx, ly) + math.hypot(rx, ry)))
    return speeds


def _confidence(samples, peak, threshold, agreement):
    if threshold is None or threshold <= 0 or peak is None:
        return 0.0
    ratio = min(1.0, max(0.0, (peak - threshold) / (peak + threshold)))
    length = min(1.0, samples / 8.0)
    agree = 0.0 if agreement is None else max(0.0, min(1.0, agreement))
    return round(0.2 + 0.4 * ratio + 0.2 * length + 0.2 * agree, 3)


def _agreement(run, start, end):
    a, b = run[start], run[end]
    dl = (b[1][0] - a[1][0], b[1][1] - a[1][1])
    dr = (b[2][0] - a[2][0], b[2][1] - a[2][1])
    nl, nr = math.hypot(*dl), math.hypot(*dr)
    if nl < 1e-6 or nr < 1e-6:
        return 0.0
    cosine = (dl[0] * dr[0] + dl[1] * dr[1]) / (nl * nr)
    scale = min(nl, nr) / max(nl, nr)
    return max(0.0, cosine) * scale


def _event(kind, run, start, end, peak, threshold, geometry, block):
    a, b = run[start], run[end]
    dx = 0.5 * ((b[1][0] - a[1][0]) + (b[2][0] - a[2][0]))
    dy = 0.5 * ((b[1][1] - a[1][1]) + (b[2][1] - a[2][1]))
    amplitude = math.hypot(dx, dy)
    return {
        "kind": kind,
        "time_ms": a[0],
        "end_ms": b[0],
        "duration_ms": b[0] - a[0],
        "amplitude_px": amplitude,
        "amplitude_deg": _deg(dx, dy, geometry),
        "peak_px_s": peak,
        "direction_deg": math.degrees(math.atan2(dy, dx)) if amplitude else None,
        "dx_px": dx,
        "dy_px": dy,
        "confidence": _confidence(end - start + 1, peak, threshold, _agreement(run, start, end)),
        "block_id": block,
        "candidate": True,
    }


def _detect(rows, gap, geometry):
    events = []
    for key, run in _binocular_runs(rows, min(gap, THRESHOLDS["fixation_gap_ms"])):
        speeds = _velocity(run)
        finite = [s for s in speeds if s is not None]
        center = _median(finite)
        spread = _mad(finite)
        if center is None or spread is None:
            continue
        threshold = center + THRESHOLDS["lambda_velocity"] * 1.4826 * max(spread, 1e-6)
        index = 0
        bursts = []
        while index < len(speeds):
            speed = speeds[index]
            if speed is None or speed <= threshold:
                index += 1
                continue
            start = index
            peak = speed
            index += 1
            while index < len(speeds) and speeds[index] is not None and speeds[index] > threshold:
                peak = max(peak, speeds[index])
                index += 1
            end = index  # sample index of last fast step's end
            duration = run[end][0] - run[start][0]
            samples = end - start + 1
            if (samples >= THRESHOLDS["min_event_samples"]
                    and THRESHOLDS["min_event_ms"] <= duration <= THRESHOLDS["max_event_ms"]):
                bursts.append((start, end, peak, duration))
        block = key[0] if key else None
        fast = []
        for start, end, peak, duration in bursts:
            item = _event("fast_event", run, start, end, peak, threshold, geometry, block)
            events.append(item)
            limit_deg = item["amplitude_deg"]
            small = ((limit_deg is not None and limit_deg <= THRESHOLDS["microsaccade_max_deg"])
                     or (limit_deg is None and item["amplitude_px"] <= THRESHOLDS["microsaccade_max_px"]))
            if small:
                micro = dict(item, kind="microsaccade")
                events.append(micro)
                fast.append(micro)
        for first, second in zip(fast, fast[1:]):
            pause = second["time_ms"] - first["end_ms"]
            if not THRESHOLDS["swj_pause_min_ms"] <= pause <= THRESHOLDS["swj_pause_max_ms"]:
                continue
            if first["direction_deg"] is None or second["direction_deg"] is None:
                continue
            delta = abs((second["direction_deg"] - first["direction_deg"] + 180) % 360 - 180)
            if delta < 120:
                continue
            back = math.hypot(first["dx_px"] + second["dx_px"], first["dy_px"] + second["dy_px"])
            span = max(first["amplitude_px"], second["amplitude_px"], 1e-6)
            if back > THRESHOLDS["swj_return_ratio"] * span:
                continue
            events.append({
                "kind": "swj",
                "time_ms": first["time_ms"],
                "end_ms": second["end_ms"],
                "duration_ms": second["end_ms"] - first["time_ms"],
                "amplitude_px": 0.5 * (first["amplitude_px"] + second["amplitude_px"]),
                "amplitude_deg": _mean([first["amplitude_deg"], second["amplitude_deg"]]),
                "peak_px_s": max(first["peak_px_s"], second["peak_px_s"]),
                "direction_deg": first["direction_deg"],
                "pause_ms": pause,
                "confidence": min(first["confidence"], second["confidence"]),
                "block_id": block,
                "candidate": True,
            })
        events.extend(_slow_patterns(run, speeds, threshold, geometry, block))
    events.sort(key=lambda item: (item["time_ms"], item["kind"]))
    return events


def _slow_patterns(run, speeds, threshold, geometry, block):
    """Медленный дрейф и малые колебания только на спокойных участках."""
    found = []
    start = None
    for index in range(len(run)):
        quiet = index == len(speeds) or speeds[index] is None or speeds[index] <= threshold
        if quiet and start is None:
            start = index
        if start is not None and (not quiet or index == len(run) - 1):
            end = index if quiet else index - 1
            piece = run[start:end + 1]
            start = None
            if len(piece) < THRESHOLDS["min_fixation_samples"]:
                continue
            found.extend(_quiet_piece(piece, geometry, block))
    return found


def _quiet_piece(run, geometry, block):
    xs = [0.5 * (p[1][0] + p[2][0]) for p in run]
    ys = [0.5 * (p[1][1] + p[2][1]) for p in run]
    times = [p[0] for p in run]
    duration = times[-1] - times[0]
    if duration < THRESHOLDS["min_fixation_ms"]:
        return []
    t = np.asarray(times, dtype=np.float64)
    t = t - t[0]
    slope_x = float(np.polyfit(t, xs, 1)[0])
    slope_y = float(np.polyfit(t, ys, 1)[0])
    drift = math.hypot(slope_x, slope_y) * duration
    found = []
    noise = _mad([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(zip(xs, ys), zip(xs[1:], ys[1:]))])
    floor = max(THRESHOLDS["drift_min_px"], 4.0 * (noise or 0.0))
    if drift >= floor:
        found.append({
            "kind": "drift",
            "time_ms": times[0],
            "end_ms": times[-1],
            "duration_ms": duration,
            "amplitude_px": drift,
            "amplitude_deg": _deg(slope_x * duration, slope_y * duration, geometry),
            "peak_px_s": math.hypot(slope_x, slope_y) * 1000.0,
            "direction_deg": math.degrees(math.atan2(slope_y, slope_x)),
            "confidence": 0.4,
            "block_id": block,
            "candidate": True,
        })
    residual = [x - (xs[0] + slope_x * (time - times[0])) for x, time in zip(xs, times)]
    reversals = 0
    previous = 0
    for a, b in zip(residual, residual[1:]):
        delta = b - a
        sign = 1 if delta > 0 else -1 if delta < 0 else 0
        if sign and previous and sign != previous:
            reversals += 1
        if sign:
            previous = sign
    span = max(residual) - min(residual) if residual else 0.0
    if (reversals >= THRESHOLDS["oscillation_min_reversals"]
            and floor <= span <= THRESHOLDS["oscillation_max_px"]):
        found.append({
            "kind": "oscillation",
            "time_ms": times[0],
            "end_ms": times[-1],
            "duration_ms": duration,
            "amplitude_px": span,
            "amplitude_deg": _deg(span, 0.0, geometry),
            "peak_px_s": None,
            "direction_deg": 0.0,
            "reversals": reversals,
            "confidence": 0.35,
            "block_id": block,
            "candidate": True,
        })
    return found


def import_binocular(path, *, block_id=1, segment=1):
    """Прочитать внешнюю запись. Время не пересэмплируется.

    CSV или JSON: time_ms либо time_s; left_x, left_y, right_x, right_y
    в пикселях экрана; необязательные left_valid, right_valid, blink.
    gaze_x/gaze_y — среднее пригодных глаз, иначе None.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["samples"] if isinstance(payload, dict) else payload
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    if not isinstance(rows, list):
        raise ValueError("Ожидался список отсчётов внешней записи")
    imported = []
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError("Отсчёт внешней записи должен быть словарём")
        time = _num(raw.get("time_ms"))
        if time is None and _num(raw.get("time_s")) is not None:
            time = _num(raw.get("time_s")) * 1000.0
        if time is None:
            raise ValueError("У отсчёта нет конечного time_ms или time_s")
        left = _eye_from_raw(raw, "left")
        right = _eye_from_raw(raw, "right")
        blink = raw.get("blink")
        if isinstance(blink, str):
            blink = blink.strip().lower() in ("1", "true", "yes")
        points = [p for p in (left, right) if p is not None]
        gaze = None
        if points and not blink:
            gaze = (sum(p[0] for p in points) / len(points),
                    sum(p[1] for p in points) / len(points))
        imported.append({
            "time_ms": time,
            "block_id": int(raw.get("block_id", block_id) or block_id),
            "segment": int(raw.get("segment", segment) or segment),
            "left_x": None if left is None else left[0],
            "left_y": None if left is None else left[1],
            "right_x": None if right is None else right[0],
            "right_y": None if right is None else right[1],
            "left_valid": left is not None,
            "right_valid": right is not None,
            "head_x": _num(raw.get("head_x")),
            "head_y": _num(raw.get("head_y")),
            "gaze_x": None if gaze is None else gaze[0],
            "gaze_y": None if gaze is None else gaze[1],
            "gaze_valid": gaze is not None,
            "blink": bool(blink) if blink is not None else False,
            "quality": 1.0 if gaze is not None else 0.0,
        })
    imported.sort(key=lambda row: row["time_ms"])
    return imported


def _eye_from_raw(raw, side):
    flag = raw.get(side + "_valid")
    if isinstance(flag, str):
        flag = flag.strip().lower() not in ("", "0", "false", "no")
    if flag is False or flag == 0:
        return None
    x = _num(raw.get(side + "_x", raw.get(side + "_gaze_x")))
    y = _num(raw.get(side + "_y", raw.get(side + "_gaze_y")))
    if x is None or y is None:
        return None
    return x, y


def assess_recording(rows, meta=None):
    """Пригодность внешней записи для поиска кандидатов событий."""
    meta = meta or {}
    gap = _gap(meta)
    runs = list(_runs(rows, gap))
    quality = _quality(rows, runs, meta)
    return {"quality": quality, "suitability": _suitability(quality, meta, _has_binocular(rows))}


def analyze_gaze(trial) -> dict:
    """Метрики фиксации, отдельное качество и кандидаты только при пригодной записи."""
    meta = trial.get("meta") or {}
    rows = trial.get("gaze") or []
    stimulus = trial.get("stimulus") or []
    gap = _gap(meta)
    geometry = _geometry(meta)
    runs = list(_runs(rows, gap))
    quality = _quality(rows, runs, meta)
    binocular = _has_binocular(rows)
    suitability = _suitability(quality, meta, binocular)
    series = []
    fixations = []
    for key, run in runs:
        block = key[0] if key else None
        if stimulus:
            # Первый кадр камеры может предшествовать фактическому показу точки.
            first = min((s["time_ms"] for s in stimulus if s.get("block_id") == block
                         and s.get("kind") == "fixation"), default=None)
            if first is not None:
                run = [p for p in run if p[0] >= first]
                if not run:
                    continue
        target = _target_at(stimulus, run[0][0], block)
        use = run[-1][0] - run[0][0] >= THRESHOLDS["min_fixation_ms"] and len(run) >= THRESHOLDS["min_fixation_samples"]
        measured = _fixation_metrics(run, target, geometry, gap) if use else None
        if measured is not None:
            measured["block_id"] = block
            measured["start_ms"] = run[0][0]
            fixations.append(measured)
        cx = measured["center_x"] if measured else _median([p[1] for p in run])
        cy = measured["center_y"] if measured else _median([p[2] for p in run])
        origin = target if target is not None else (cx, cy)
        for time, x, y, row in run:
            series.append({
                "time_ms": time,
                "block_id": block,
                "segment": row.get("segment"),
                "dx_px": None if origin is None or origin[0] is None else x - origin[0],
                "dy_px": None if origin is None or origin[1] is None else y - origin[1],
                "gaze_x": x,
                "gaze_y": y,
            })
    events = []
    notes = list(_NOTES)
    if suitability["suitable"]:
        events = _detect(rows, gap, geometry)
        notes.append("Кандидаты найдены только как технические события записи.")
    else:
        notes.append("Недостаточно точности оборудования или данных. Кандидаты быстрых событий "
                     "не искались: " + "; ".join(suitability["reasons"]) + ".")
    if meta.get("tracker") in ("mediapipe", "webcam", None) or meta.get("tracker") != "external":
        notes.append("Отклонения этой записи нельзя считать тремором или микросаккадами.")

    def pooled(name):
        values = [item.get(name) for item in fixations if item.get(name) is not None]
        return _mean(values)

    def counted(name):
        values = [item.get(name) for item in fixations if item.get(name) is not None]
        return sum(values) if values else None

    metrics = {
        "valid_pct": quality["valid_pct"],
        "rms_px": pooled("rms_px"),
        "mad_x_px": pooled("mad_x_px"),
        "mad_y_px": pooled("mad_y_px"),
        "bcea_px2": pooled("bcea_px2"),
        "mean_error_px": pooled("mean_error_px"),
        "sd_x_px": pooled("sd_x_px"),
        "sd_y_px": pooled("sd_y_px"),
        "rms_s2s_px": pooled("rms_s2s_px"),
        "dispersion_px": pooled("dispersion_px"),
        "path_px": pooled("path_px"),
        "drift_px": pooled("drift_px"),
        "exit_count": counted("exit_count"),
        "recovery_count": counted("recovery_count"),
        "recovery_ms": pooled("recovery_ms"),
        "fixation_count": len(fixations),
        "rate_hz": quality["rate_hz"],
        "noise_step_px": quality["noise_step_px"],
        "head_shift": quality["head_shift"],
        "repeat_shift_px": quality["repeat_shift_px"],
        "candidate_count": len(events) if suitability["suitable"] else None,
    }
    duration = quality["duration_ms"]
    return {
        "metrics": metrics,
        "series": series,
        "events": events,
        "notes": notes,
        "quality": quality,
        "suitability": suitability,
        "fixations": fixations,
        "duration_ms": duration,
        "thresholds": dict(THRESHOLDS),
    }
