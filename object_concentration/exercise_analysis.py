"""Описательные показатели упражнения, без моделей и внешних наборов данных.

Экспериментальный индекс (не диагноз): в конце полного окна 3000 мс, шаг
100 мс, вычисляется 100 * (0.5 V + 0.3 P + 0.2 C). V — доля валидных
наблюдений на объекте ИЛИ каретке, P — доля времени внутри зазора.
C — средняя по времени положительная проекция суммы действий на направление
к цели, делённая на сумму модулей действий. Взаимное гашение не даёт баллов;
бездействие уместно только внутри зазора. Все компоненты в [0, 1].

Нужно не менее трёх валидных измерений, не менее 60% валидных и покрытие
окна без разрывов более 250 мс (включая края). При потере данных после
оценки или паузе строка с None сбрасывает последнее значение в timeline.
Период начинается с первого значения >= 70 при удержании не менее 2000 мс.
Конец — первое наблюдаемое падение ниже порога или последняя оценка перед
разрывом. Разрыв сам по себе не считается падением. Время — от начала сессии.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import groupby, pairwise
from math import hypot, isfinite, sqrt
from statistics import fmean, median

from object_concentration.exercise_input import hand_metrics


_DEFAULTS = dict(window_ms=3000, step_ms=100, threshold=70, sustain_ms=2000,
                 weights=(0.5, 0.3, 0.2))
_MAX_GAP_MS = 250


def _mean(values):
    return fmean(values) if values else None


def _pct(count, total):
    return 100 * count / total if total else None


@dataclass
class _Segment:
    physics: list
    controls: list
    gaze: list
    scores: list = field(default_factory=list)


def _by_block(rows):
    ordered = sorted(rows, key=lambda r: (r["block_id"], r["time_ms"]))
    return {b: list(group) for b, group in groupby(ordered, lambda r: r["block_id"])}


def _segments(physics, controls, gaze, events):
    """Паузы уже вычтены из часов. Состояние слева действует до границы."""
    start, end = physics[0]["time_ms"], physics[-1]["time_ms"]
    cuts = {r["time_ms"] for r in events if r["event"] in ("pause", "resume")}
    gaze_cuts = {}
    for index, (a, b) in enumerate(pairwise(gaze), 1):
        if a.get("segment") != b.get("segment"):
            t = next((c for c in cuts if a["time_ms"] <= c <= b["time_ms"]), b["time_ms"])
            cuts.add(t)
            # При совпадении меток по обе стороны паузы решает номер сегмента.
            gaze_cuts[t] = index
    bounds = [start, *sorted(t for t in cuts if start < t < end), end]
    times = [r["time_ms"] for r in physics]
    gaze_times = [r["time_ms"] for r in gaze]
    parts = []
    for lo, hi in pairwise(bounds):
        i, j = bisect_left(times, lo), bisect_left(times, hi)
        rows = physics[i:j] if hi < end else physics[i:]
        if not rows or rows[0]["time_ms"] > lo:
            rows.insert(0, dict(physics[i - 1], time_ms=lo))
        if hi < end:
            rows.append(dict(rows[-1], time_ms=hi))

        commands = [r for r in controls if lo <= r["time_ms"] < hi or r["time_ms"] == hi == end]
        first = gaze_cuts.get(lo, bisect_left(gaze_times, lo))
        last = (bisect_right(gaze_times, hi) if hi == end
                else gaze_cuts.get(hi, bisect_left(gaze_times, hi)))
        parts.append(_Segment(rows, commands, gaze[first:last]))
    return parts


def _motion(parts):
    # Между отсчётами сохраняется предыдущее состояние. Последний отсчёт
    # закрывает интервал и может зафиксировать выход/возврат, но не добавляет dt.
    duration = inside = distance = squares = longest = maximum = 0.0
    exits = 0
    returns = []
    for part in parts:
        outside_since = None
        run = 0.0
        for row, nxt in pairwise(part.physics):
            t = nxt["time_ms"]
            dt = t - row["time_ms"]
            d = row["distance_to_target"]
            duration += dt
            distance += d * dt
            squares += d * d * dt
            if row["object_inside"]:
                inside += dt
                run += dt
                longest = max(longest, run)
                if not nxt["object_inside"]:
                    exits += 1
                    outside_since = t
            else:
                run = 0
                if nxt["object_inside"] and outside_since is not None:
                    returns.append(t - outside_since)
                    outside_since = None
        maximum = max(maximum, max(r["distance_to_target"] for r in part.physics))
    return dict(duration_ms=duration, inside_pct=_pct(inside, duration),
                mean_distance=distance / duration if duration else None,
                max_distance=maximum if parts else None,
                rmse=sqrt(squares / duration) if duration else None,
                exits=exits, returns_ms=returns, mean_return_ms=_mean(returns),
                max_hold_ms=longest)


def _gaze(parts):
    samples = [r for p in parts for r in p.gaze]
    valid = [r for r in samples if r["gaze_valid"]]
    speeds = [r["gaze_speed_px_s"] for r in valid if r.get("gaze_speed_px_s") is not None]
    angular = [r["gaze_speed_deg_s"] for r in valid if r.get("gaze_speed_deg_s") is not None]
    fast = [r["fast_shift"] for r in valid if r.get("fast_shift") is not None]
    switches = [r["transition_ms"] for r in valid if r.get("transition_ms") is not None]
    fixations, intervals = [], []
    for part in parts:
        # Длительность одной фиксации может повторяться или нарастать от кадра к кадру.
        durations = {}
        for r in part.gaze:
            fid = r.get("fixation_id")
            if r["gaze_valid"] and fid is not None and fid > 0:
                durations[fid] = max(durations.get(fid, 0), r.get("fixation_duration_ms") or 0)
        fixations.extend(durations.values())
        intervals.extend(b["time_ms"] - a["time_ms"] for a, b in pairwise(part.gaze)
                         if b["time_ms"] > a["time_ms"])
    # Отдельно считаем невалидные кадры и оценку потерянных по типичному шагу.
    cadence = median(intervals) if intervals else None
    gaps = [dt for dt in intervals if dt > 1.5 * cadence]
    n = len(valid)
    return dict(gaze_samples=len(samples), valid_pct=_pct(n, len(samples)),
                invalid_samples=len(samples) - n,
                on_object_pct=_pct(sum(r["on_object"] for r in valid), n),
                on_target_pct=_pct(sum(r["on_target"] for r in valid), n),
                outside_pct=_pct(sum(not (r["on_object"] or r["on_target"]) for r in valid), n),
                fixations=len(fixations), mean_fixation_ms=_mean(fixations),
                max_fixation_ms=max(fixations, default=None),
                switches=len(switches), mean_transition_ms=_mean(switches),
                mean_gaze_speed_px_s=_mean(speeds), max_gaze_speed_px_s=max(speeds, default=None),
                mean_gaze_speed_deg_s=_mean(angular), max_gaze_speed_deg_s=max(angular, default=None),
                fast_shifts=sum(fast) if fast else None,
                gaze_hz=1000 / fmean(intervals) if intervals else None,
                gaze_gaps=len(gaps), max_gaze_gap_ms=max(intervals, default=None),
                missing_samples=sum(round(dt / cadence) - 1 for dt in gaps))


def _correction(row):
    lx, ly = row["left_x"], row["left_y"]
    rx, ry = row["right_x"], row["right_y"]
    effort = hypot(lx, ly) + hypot(rx, ry)
    if not effort:
        return float(row["object_inside"])
    dx, dy = row["target_x"] - row["object_x"], row["target_y"] - row["object_y"]
    distance = hypot(dx, dy)
    if not distance:
        return 0.0
    projection = ((lx + rx) * dx + (ly + ry) * dy) / (effort * distance)
    return min(1.0, max(0.0, projection))


def _scores(part, config):
    rows, gaze = part.physics, part.gaze
    window, step = config["window_ms"], config["step_ms"]
    times = [r["time_ms"] for r in rows]
    gt = [r["time_ms"] for r in gaze]
    if len(gt) < 3 or times[-1] - times[0] < window:
        return []
    # Первообразные по физическому времени; края окна могут быть между кадрами.
    holds, corrections = [0.0], [0.0]
    for a, b in pairwise(rows):
        dt = b["time_ms"] - a["time_ms"]
        holds.append(holds[-1] + dt * a["object_inside"])
        corrections.append(corrections[-1] + dt * _correction(a))

    def integral(t):
        i = bisect_right(times, t) - 1
        dt = t - times[i]
        return (holds[i] + dt * rows[i]["object_inside"],
                corrections[i] + dt * _correction(rows[i]))

    weights = config["weights"]
    scores = []
    count = int((times[-1] - times[0] - window) / step) + 1
    for i in range(count):
        lo = times[0] + i * step
        hi = lo + window
        frames = gaze[bisect_left(gt, lo):bisect_right(gt, hi)]
        valid = [r for r in frames if r["gaze_valid"]]
        if len(valid) < 3 or len(valid) < 0.6 * len(frames):
            continue
        stamps = [lo, *(r["time_ms"] for r in valid), hi]
        if any(b - a > _MAX_GAP_MS for a, b in pairwise(stamps)):
            continue
        visual = sum(r["on_object"] or r["on_target"] for r in valid) / len(valid)
        p0, c0 = integral(lo)
        p1, c1 = integral(hi)
        components = (visual, (p1 - p0) / window, (c1 - c0) / window)
        score = 100 * sum(w * v for w, v in zip(weights, components)) / sum(weights)
        scores.append(dict(time_ms=hi, block_id=rows[0]["block_id"],
                           feedback_enabled=rows[0]["feedback_enabled"],
                           concentration_score=min(100.0, max(0.0, score))))
    return scores


def _focus(parts, config):
    periods, drops, values = [], [], []
    peak = peak_ms = None
    for part in parts:
        start = last = None
        for row in part.scores:
            t, score = row["time_ms"], row["concentration_score"]
            values.append(score)
            if peak is None or score > peak:
                peak, peak_ms = score, t
            if start is not None and t - last > config["step_ms"] + 1e-6:
                if last - start >= config["sustain_ms"]:
                    periods.append([start, last])
                start = None
            if score >= config["threshold"]:
                if start is None:
                    start = t
            elif start is not None:
                if t - start >= config["sustain_ms"]:
                    periods.append([start, t])
                    drops.append(t)
                start = None
            last = t
        if start is not None and last - start >= config["sustain_ms"]:
            periods.append([start, last])
    durations = [end - start for start, end in periods]
    return dict(mean_score=_mean(values), max_score=peak, peak_ms=peak_ms,
                onset_ms=periods[0][0] if periods else None, periods=periods,
                period_durations_ms=durations, concentrated_ms=sum(durations),
                max_period_ms=max(durations, default=0), drops=len(drops), drop_times_ms=drops)


def _summarize(parts, config):
    # Для hand_metrics пауза равнозначна границе блока: реакции не переносятся.
    physics, controls = [], []
    previous = None
    for i, part in enumerate(parts, 1):
        block = part.physics[0]["block_id"]
        # Возобновление посреди импульса не является новым стимулом.
        continuing = previous["disturbance_id"] if previous and previous["block_id"] == block else 0
        for row in part.physics:
            if continuing and row["disturbance_id"] == continuing:
                row = dict(row, disturbance_id=0)
            else:
                continuing = 0
            physics.append(row if block == i else dict(row, block_id=i))
        controls.extend(dict(row, block_id=i) for row in part.controls)
        previous = part.physics[-1]
    return {**_motion(parts), **_gaze(parts), **_focus(parts, config),
            "hands": hand_metrics(physics, controls)}


def _disturbances(rows):
    """Проверяем именно приложенные возмущения, а не только seed пары."""
    sequence = []
    for row in rows:
        state = (row.get("disturbance_id"), row.get("disturbance_x"), row.get("disturbance_y"))
        if None in state:
            return None
        if not sequence or state != sequence[-1][1]:
            sequence.append((round(row["time_ms"] - rows[0]["time_ms"], 3), state))
    return sequence


def _differences(a, b):
    # Знак относится к A−B. Для расстояния/задержки меньше обычно лучше.
    result = {}
    for name in ("inside_pct", "mean_distance", "max_distance", "rmse", "exits",
                 "mean_return_ms", "max_hold_ms", "valid_pct", "on_object_pct",
                 "on_target_pct", "outside_pct", "fixations", "mean_fixation_ms",
                 "switches", "mean_transition_ms", "mean_gaze_speed_px_s",
                 "mean_score", "max_score", "concentrated_ms", "max_period_ms", "drops"):
        x, y = a[name], b[name]
        if name in ("fixations", "switches") and (not a["valid_pct"] or not b["valid_pct"]):
            x = None
        if name in ("concentrated_ms", "max_period_ms", "drops") and (
                a["mean_score"] is None or b["mean_score"] is None):
            x = None
        result[name] = x - y if x is not None and y is not None else None
    for hand in ("left", "right"):
        for name, x in a["hands"][hand].items():
            y = b["hands"][hand][name]
            result[f"{hand}.{name}"] = x - y if x is not None and y is not None else None
    for name in ("simultaneous_ms", "cancellation_ms"):
        result[name] = a["hands"][name] - b["hands"][name]
    return result


def _summary(delta):
    fields = (("inside_pct", "удержание", "п.п."), ("rmse", "RMSE", "пкс"),
              ("left.active_ms", "активность левой", "мс"),
              ("right.active_ms", "активность правой", "мс"),
              ("left.reaction_ms", "реакция левой", "мс"),
              ("right.reaction_ms", "реакция правой", "мс"),
              ("on_object_pct", "взгляд на объекте", "п.п."),
              ("mean_score", "индекс сосредоточенности", "балла"))
    text = []
    for name, label, unit in fields:
        d = delta[name]
        change = "недостаточно данных" if d is None else f"{round(d, 2) or 0:+.2f} {unit}"
        text.append(f"{label}: {change}")
    difference = round(delta["inside_pct"], 1)
    if not difference:
        verdict = "Удержание одинаково с точностью до 0,1 п. п."
    else:
        direction = "дольше" if difference > 0 else "меньше"
        verdict = f"С подсветкой объект удерживали {direction} на {abs(difference):.1f} п. п."
    return verdict + " Различия A (с подсветкой) − B (без неё): " + "; ".join(text) + "."


def _comparison(metadata, blocks, parts, config):
    order = metadata.get("order")
    groups = {"A": [], "B": []}
    complete = (order in ("ABBA", "BAAB") and set(blocks) == {1, 2, 3, 4}
                and metadata.get("block_seconds") is not None
                and metadata.get("status", "completed") in ("complete", "completed", "finished"))
    for block, rows in blocks.items():
        condition = "A" if rows[0]["feedback_enabled"] else "B"
        groups[condition].extend(parts[block])
        length = rows[-1]["time_ms"] - rows[0]["time_ms"]
        if (not complete or order[block - 1] != condition or length <= 0
                or abs(length - metadata["block_seconds"] * 1000) > 1
                or any(r["feedback_enabled"] != rows[0]["feedback_enabled"] for r in rows)):
            complete = False
    result = {key: _summarize(group, config) for key, group in groups.items()}
    pairs = []
    if complete:
        for i, j in ((1, 2), (3, 4)):
            a, b = (i, j) if order[i - 1] == "A" else (j, i)
            pattern = _disturbances(blocks[a])
            matched = pattern is not None and pattern == _disturbances(blocks[b])
            pair = dict(A=a, B=b, matched=matched)
            if matched:
                pair["differences"] = _differences(_summarize(parts[a], config),
                                                   _summarize(parts[b], config))
            pairs.append(pair)
    comparable = complete and all(p["matched"] for p in pairs)
    delta = _differences(result["A"], result["B"]) if comparable else {}
    # Нельзя сопоставлять реакцию или индекс из двух разных неполных пар.
    for key in delta:
        if any(p["differences"][key] is None for p in pairs):
            delta[key] = None
    summary = (_summary(delta) if comparable else
               "Недостаточно данных: нужны четыре полных блока ABBA/BAAB "
               "с одинаковыми возмущениями в парах 1–2 и 3–4.")
    return dict(**result, order=order, pairs=pairs, comparable=comparable,
                differences=delta, summary=summary)


def _score_stream(parts, step):
    """Сбрасывать перенос последней оценки в build_timeline на разрывах."""
    stream = []
    for part, following in pairwise([*parts, None]):
        end = part.physics[-1]["time_ms"]
        paused = following and following.physics[0]["block_id"] == part.physics[0]["block_id"]
        for i, row in enumerate(part.scores):
            stream.append(row)
            reset = row["time_ms"] + step
            if i + 1 < len(part.scores):
                if part.scores[i + 1]["time_ms"] <= reset + 1e-6:
                    continue
            elif paused:
                reset = min(reset, end)
            elif reset > end:
                continue
            stream.append(dict(row, time_ms=reset, concentration_score=None))
    return stream


def analyze(metadata, physics, controls, gaze, events):
    """Вернуть JSON-совместимые метрики и оценки для timeline после annotate_gaze."""
    config = {**_DEFAULTS, **metadata.get("analysis", {})}
    weights = config["weights"]
    if (not isinstance(weights, (list, tuple)) or len(weights) != 3
            or any(not isfinite(w) or w < 0 for w in weights) or not isfinite(sum(weights))
            or not all(isfinite(config[k]) for k in ("window_ms", "step_ms", "sustain_ms"))
            or not sum(weights) or config["window_ms"] <= 0 or config["step_ms"] <= 0
            or config["sustain_ms"] < 0 or not 0 <= config["threshold"] <= 100):
        raise ValueError("Некорректные параметры анализа упражнения")
    blocks, hands, eyes, markers = map(_by_block, (physics, controls, gaze, events))
    camera = metadata.get("tracker", True) not in (False, None, "none", "off", "disabled")
    parts = {}
    for b, rows in blocks.items():
        parts[b] = _segments(rows, hands.get(b, []), eyes.get(b, []), markers.get(b, []))
        if camera:
            for part in parts[b]:
                part.scores = _scores(part, config)
    all_parts = [part for group in parts.values() for part in group]
    metrics = _summarize(all_parts, config)
    metrics["comparison"] = _comparison(metadata, blocks, parts, config)
    return metrics, _score_stream(all_parts, config["step_ms"])
