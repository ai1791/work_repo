"""Время взгляда в поле, независимо от движений рук и успеха управления.

Время между двумя соседними пригодными отсчётами относим к области первого.
Ничего не достраиваем до/после ряда, через моргания, паузы или потери точки.
Это наблюдение направления взгляда, не измерение сознательного внимания.
"""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import isfinite
from statistics import fmean


def _number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if isfinite(result) else None


def _answers(trial):
    """Одно предъявление на индекс, даже если оно показано много кадров."""
    shapes, responses, ratings = {}, {}, {}
    for row in trial.get("stimulus", ()):
        if row.get("kind") == "shape":
            block = shapes.setdefault(row["block_id"], {})
            block[row.get("index", len(block))] = row.get("shape")
    for row in trial.get("events", ()):
        value = _number(row.get("detail"))
        if value is None:
            continue
        if row["event"] == "response" and value >= 0 and value.is_integer():
            responses[row["block_id"]] = int(value)
        elif row["event"] == "rating" and 0 <= value <= 10:
            ratings[row["block_id"]] = value

    answers = []
    for block in sorted(shapes.keys() | responses.keys() | ratings.keys()):
        items = shapes.get(block, {}).values()
        expected = None
        if items and all(s in ("circle", "square", "triangle") for s in items):
            expected = sum(s == "circle" for s in items)
        response = responses.get(block)
        error = None if expected is None or response is None else abs(response - expected)
        answers.append(dict(block_id=block, expected=expected, response=response,
                            count_error=error, rating=ratings.get(block)))
    errors = [a["count_error"] for a in answers if a["count_error"] is not None]
    return answers, dict(count_error=fmean(errors) if errors else None,
                         rating=fmean(ratings.values()) if ratings else None)


def _runs(trial, gap):
    meta = trial["meta"]
    width, height = _number(meta.get("width")), _number(meta.get("height"))
    if not (width and height and min(width, height) > 0) or meta.get("tracker") == "none":
        return
    # MediaPipe уже отбрасывает точки вне экрана. Сравнение со всем экраном
    # дало бы 100% для любой записи. Область задаётся ДО предъявления пробы.
    x0, y0, x1, y1 = meta.get("work_area", (0, 0, 1, 1))
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Область внимания должна лежать в пределах экрана")
    run = []
    key = None
    for row in trial.get("gaze", ()):
        current = row["block_id"], row.get("segment")
        t = _number(row["time_ms"])
        x = _number(row.get("filtered_x", row.get("gaze_x")))
        y = _number(row.get("filtered_y", row.get("gaze_y")))
        valid = (row.get("gaze_valid") and not row.get("blink")
                 and t is not None and x is not None and y is not None)
        if run and (not valid or current != key or not 0 < t - run[-1][0] <= gap):
            if len(run) > 1:
                yield key, run
            run = []
        if valid:
            key = current
            run.append((t, x0 * width <= x < x1 * width and y0 * height <= y < y1 * height))
    if len(run) > 1:
        yield key, run


def _windows(run, window, step):
    times = [t for t, inside in run]
    cumulative = [0.]
    for (t, inside), (end, _) in pairwise(run):
        cumulative.append(cumulative[-1] + (end - t if inside else 0))

    def integral(t):
        i = bisect_right(times, t) - 1
        return cumulative[i] + (t - times[i] if run[i][1] else 0)

    count = int((times[-1] - times[0] - window) // step) + 1
    for index in range(count):
        start = times[0] + index * step
        end = start + window
        pct = None
        if bisect_right(times, end) - bisect_left(times, start) >= 3:
            duration = integral(end) - integral(start)
            pct = max(0., min(100., 100 * duration / window))
        yield end, pct


def _excursions(run, minimum):
    """Нужен видимый выход. Правое цензурирование не даёт времени возврата."""
    start = None
    for (_, previous), (t, inside) in pairwise(run):
        if previous and not inside:
            start = t
        if inside and start is not None:
            if t - start >= minimum:
                yield dict(event="distraction", time_ms=start, end_ms=t, return_ms=t - start)
            start = None
    if start is not None and run[-1][0] - start >= minimum:
        yield dict(event="distraction", time_ms=start, end_ms=run[-1][0], return_ms=None)


def _periods(windows, threshold, sustain):
    def above(point):
        pct = point[1]
        return None if pct is None else pct >= threshold

    seen_high = False
    for high, points in groupby(windows, above):
        if high is None:
            seen_high = False
            continue
        start = next(points)[0]
        end = max((time for time, _ in points), default=start)
        if end - start >= sustain and (high or seen_high):
            yield dict(event="period" if high else "decline", time_ms=start, end_ms=end)
            seen_high = high


def analyze_attention(trial):
    """Доля по времени пригодных интервалов; динамика — по концам полных окон."""
    config = trial["meta"].get("analysis", {})
    window = float(config.get("window_ms", 3000))
    step = float(config.get("step_ms", 100))
    sustain = float(config.get("sustain_ms", 2000))
    threshold = float(config.get("threshold", 70))
    gap = float(config.get("gaze_gap_ms", 150))
    minimum = float(config.get("distraction_ms", 200))
    if (not all(map(isfinite, (window, step, sustain, threshold, gap, minimum)))
            or min(window, step, gap) <= 0 or min(sustain, minimum) < 0
            or not 0 <= threshold <= 100):
        raise ValueError("Некорректные параметры окон зрительного внимания")

    notes = [
        "Взгляд в пределах рабочего поля не доказывает сознательного внимания. "
        "Это не диагноз. Точность управления и устойчивость фиксации в оценку не входят.",
        f"Доля по времени между соседними пригодными точками (до {gap:g} мс). "
        f"Окно {window:g} мс, шаг {step:g} мс, от трёх точек, без разрывов. "
        f"Начало и снижение — первые концы окон устойчиво ≥ или < {threshold:g}% "
        f"в течение {sustain:g} мс, снижение только после высокого периода в том же ряду.",
        f"Отвлечение — наблюдаемый выход из поля на ≥ {minimum:g} мс. "
        "Время возврата считается только для завершённых выходов.",
    ]
    if "work_area" in trial["meta"]:
        notes.append("Рабочая область в долях экрана (лево, верх, право, низ): "
                     + str(trial["meta"]["work_area"]) + ". Отслеживание объекта вне неё "
                     "также может давать выход из области.")
    answers, metrics = _answers(trial)
    if trial["name"] == "attention":
        errors = [a["count_error"] for a in answers if a["count_error"] is not None]
        metrics.update(correct_pct=100 * errors.count(0) / len(errors) if errors else None,
                       error_range=max(errors) - min(errors) if len(errors) > 1 else None)
        notes.append("Ошибка счёта — средняя абсолютная ошибка числа кругов по блокам "
                     "с ответом. Самооценка 0–10 учитывается отдельно.")
    total = inside = 0.
    events, series = [], []
    for (block, segment), run in _runs(trial, gap):
        fields = dict(block_id=block, segment=segment)
        total += run[-1][0] - run[0][0]
        inside += sum(t1 - t0 for (t0, in_field), (t1, _) in pairwise(run) if in_field)
        windows = list(_windows(run, window, step))
        if series and windows:
            series.append(dict(fields, time_ms=run[0][0], visual_pct=None))
        series.extend(dict(fields, time_ms=t, visual_pct=pct) for t, pct in windows)
        events.extend(dict(fields, **e) for e in _excursions(run, minimum))
        events.extend(dict(fields, **e) for e in _periods(windows, threshold, sustain))

    if trial["meta"].get("research_trial"):
        duration = trial.get("duration_ms") or max((r["time_ms"] for r in trial.get("events", ())
                                                   if r["event"] == "block_end"), default=0)
        coverage = 100 * total / duration if duration else None
        metrics["coverage_pct"] = coverage
        min_coverage = float(config.get("min_coverage_pct", 70))
        if total < min(window, 1000) or coverage is None or coverage < min_coverage:
            notes.append(f"Недостаточно данных: нужно ≥{min_coverage:g}% времени пробы "
                         "и не менее секунды пригодных интервалов (или одного короткого окна).")
            total = inside = 0.
            events, series = [], []
    events.sort(key=lambda e: e["time_ms"])
    periods = [e for e in events if e["event"] == "period"]
    distractions = [e for e in events if e["event"] == "distraction"]
    returns = [e["return_ms"] for e in distractions if e["return_ms"] is not None]
    peak = max((w for w in series if w["visual_pct"] is not None),
               key=lambda w: w["visual_pct"], default=None)
    if peak is None:
        notes.append("Нет пригодных полных окон: динамика не оценивается.")
    if not total:
        notes.append("Нет пригодных интервалов взгляда. Пропуски не означают отвлечение.")
    inside = min(inside, total)  # погрешность суммирования дробных меток
    metrics.update(
        visual_pct=100 * (inside / total) if total else None,
        usable_ms=total or None, inside_ms=inside if total else None,
        outside_ms=total - inside if total else None,
        distractions=len(distractions) if total else None,
        mean_return_ms=fmean(returns) if returns else None,
        periods=len(periods) if peak else None,
        sustained_ms=sum(e["end_ms"] - e["time_ms"] for e in periods) if peak else None,
        onset_ms=periods[0]["time_ms"] if periods else None,
        peak_ms=peak["time_ms"] if peak else None,
        peak_pct=peak["visual_pct"] if peak else None,
        decline_ms=next((e["time_ms"] for e in events if e["event"] == "decline"), None),
    )
    return dict(metrics=metrics, series=series, events=events, notes=notes,
                periods=periods, answers=answers)
