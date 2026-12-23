"""Точность и задержки слежения за фактически показанной целью.

Координаты поля: пкс, X вправо, Y вниз. Взгляд берётся по времени захвата
и координатам до фильтра annotate_gaze: временное сглаживание добавило бы
собственное запаздывание. display — ступенчатая функция, последнее уже
показанное состояние. Без display применяется stimulus либо physics объекта,
с явной отметкой в notes. При наличии display пропуск кадра не заменяется
моделью. Публичный estimate_lag принимает произвольные временные ряды.

Технические настройки (не нормы и не параметры заболевания):
* analysis.gaze_gap_ms: 150 — максимальный интервал между валидными
  измерениями взгляда. Больший разрыв закрывает эпизод без восстановления.
* Поиск лага: ±min(500 мс, половина длительности непрерывного ряда).
  Граница техническая и не является утверждением о физиологической задержке.
  Это ограничение поиска, а не утверждение о физиологической задержке.
* analysis.pursuit_max_frequency_hz: 4 — верхняя граница частоты синусоиды
  для поиска периодических повторов; не описывает ожидаемый тремор.
* Минимум 12 валидных измерений, 500 мс, частота отсчётов хотя бы в 8 раз
  выше частоты стимула для фазовых метрик. Минимум |r|=0,5 для оценки лага.
  Корреляция и фазовое отставание требуют изменяющихся сигналов.
* analysis.pursuit_error_px: по умолчанию 5% диагонали поля, но не менее
  1 пкс — допуск для описания срыва. pursuit_hold_ms: 100 — устойчивое
  превышение допуска и пребывание внутри него. Погрешность трекера задаётся
  вызывающей стороной; автоматически этот допуск не считается саккадой.
* analysis.pursuit_reaction_px: 1% диагонали, но не менее 1 пкс. Отклонение
  объекта и изменение взгляда — смещение на этот допуск от положения до
  импульса. Реакция руки — ненулевое действие ЛИБО изменение вектора на 0,1
  (безразмерные оси). Если действие уже есть, порог применяется к изменению.
* analysis.pursuit_stabilize_ms: 200 — устойчивый возврат в зазор после его
  покидания. Технический предел поиска реакции: 2000 мс, обрезается следующим
  импульсом, паузой и концом блока. Необнаруженные реакции остаются None.

RMSE/MAE рассчитаны по валидным отсчётам, а не интегралом по времени.
Совместные скорости — перемещение / интервал; раздельные — модуль приращения
соответствующей координаты. Никакие догоняющие саккады не реконструируются.
Срыв — интервал превышения допуска; пропуск трекинга — невалидный взгляд или
разрыв ряда. На каретке отдельно измеряются начало импульса модели,
фактическое предъявление, реакции и возвращение. Порядок строится по времени;
одновременные измерения сохраняют равный порядок, вымышленного порядка нет.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import atan2, cos, degrees, hypot, isfinite, pi, sin, sqrt
from statistics import fmean, median


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


def _get(row, name):
    return _number(row.get(name))


def _mean(values):
    values = [v for v in values if v is not None and isfinite(v)]
    return fmean(values) if values else None


def _aligned(times_ms, target, gaze):
    """Внешние массивы не меняются; невалидная координата обозначена None."""
    if len(times_ms) != len(target) or len(times_ms) != len(gaze):
        raise ValueError("Длины времён, цели и взгляда должны совпадать")
    rows = []
    previous = None
    for t, x, y in zip(times_ms, target, gaze):
        t = _number(t)
        if t is None or (previous is not None and t <= previous):
            raise ValueError("Время должно быть конечным и строго возрастающим")
        previous = t
        rows.append((t, _number(x), _number(y)))
    return rows


def _runs(rows, max_gap_ms=150):
    runs, current = [], []
    for row in rows:
        broken = row[1] is None or row[2] is None
        if current and (broken or row[0] - current[-1][0] > max_gap_ms):
            if current:
                runs.append(current)
            current = []
        if not broken:
            current.append(row)
    if current:
        runs.append(current)
    return runs


def _pearson(x, y):
    if len(x) < 3:
        return None
    mx, my = fmean(x), fmean(y)
    xx = sum((v - mx) ** 2 for v in x)
    yy = sum((v - my) ** 2 for v in y)
    if xx <= 1e-15 or yy <= 1e-15:
        return None
    return max(-1.0, min(1.0, sum((a - mx) * (b - my) for a, b in zip(x, y))
                         / sqrt(xx * yy)))


def _correlation_at(runs, lag_ms):
    """Для газа(t) ищем цель(t-lag): положительный лаг означает отставание."""
    target, gaze = [], []
    for run in runs:
        times = [r[0] for r in run]
        for t, _, g in run:
            at = t - lag_ms
            if at < times[0] or at > times[-1]:
                continue
            i = bisect_right(times, at)
            if i == 0:
                value = run[0][1]
            elif i == len(run):
                value = run[-1][1]
            else:
                a, b = run[i - 1], run[i]
                q = (at - a[0]) / (b[0] - a[0])
                value = a[1] + q * (b[1] - a[1])
            target.append(value)
            gaze.append(g)
    return _pearson(target, gaze), len(target)


def estimate_lag(times_ms, target, gaze):
    """Лаг взгляда в мс или None; отрицательное значение означает опережение.

    Входы — одинаковые по длине последовательности, None обозначает пропуск.
    Время строго возрастает. Поиск кросс-корреляцией с шагом 1 мс и локальным
    параболическим уточнением. Разрывы >150 мс не интерполируются.
    Неоднозначный периодический максимум не выдаётся за достоверный лаг.
    """
    rows = _aligned(times_ms, target, gaze)
    runs = [r for r in _runs(rows) if len(r) >= 12 and r[-1][0] - r[0][0] >= 500]
    if not runs:
        return None
    duration = sum(r[-1][0] - r[0][0] for r in runs)
    window = min(500.0, duration / 2)
    steps = range(-int(window), int(window) + 1)
    scores = [(lag, *_correlation_at(runs, lag)) for lag in steps]
    scores = [(lag, r) for lag, r, n in scores if r is not None and n >= 12]
    if not scores:
        return None
    lag, best = max(scores, key=lambda p: (p[1], -abs(p[0])))
    if best < 0.5:
        return None
    lookup = dict(scores)
    peaks = []
    for i, (t, r) in enumerate(scores):
        left = scores[i - 1][1] if i else r - 1
        right = scores[i + 1][1] if i + 1 < len(scores) else r - 1
        if r >= left and r >= right:
            peaks.append((t, r))
    rivals = [r for t, r in peaks if abs(t - lag) > 40 and r >= best - 0.02]
    if rivals:
        return None
    if lag - 1 in lookup and lag + 1 in lookup:
        left, right = lookup[lag - 1], lookup[lag + 1]
        curvature = left - 2 * best + right
        if curvature < -1e-12:
            lag += max(-0.5, min(0.5, 0.5 * (left - right) / curvature))
    return float(lag)


def _phasor(rows, frequency):
    """МНК синус+косинус+постоянная; без предположения равномерной сетки."""
    if len(rows) < 12 or frequency is None or frequency <= 0:
        return None
    start = rows[0][0]
    if rows[-1][0] - start < 1000 / frequency:
        return None
    # Нормальные уравнения: независимы от абсолютного начала времени.
    a = [[0.0] * 4 for _ in range(3)]
    for t, x, y in rows:
        phase = 2 * pi * frequency * (t - start) / 1000
        basis = (sin(phase), cos(phase), 1.0)
        for i in range(3):
            for j in range(3):
                a[i][j] += basis[i] * basis[j]
            a[i][3] += basis[i] * x
    for col in range(3):
        pivot = max(range(col, 3), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-9:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        a[col] = [v / divisor for v in a[col]]
        for i in range(3):
            if i != col:
                factor = a[i][col]
                a[i] = [v - factor * w for v, w in zip(a[i], a[col])]
    return complex(a[0][3], a[1][3])


def _run_frequency(run, column, maximum):
    values = [r[column] for r in run]
    span = max(values) - min(values)
    if span <= 1e-9:
        return None
    center = median(values)
    crossings = []
    for a, b in pairwise(run):
        if a[column] <= center < b[column]:
            crossings.append(a[0] + (b[0] - a[0]) * (center - a[column])
                             / (b[column] - a[column]))
    periods = [b - a for a, b in pairwise(crossings)]
    if len(periods) < 2:
        return None
    period = median(periods)
    if period <= 0 or max(periods) - min(periods) > 0.2 * period:
        return None
    frequency = 1000 / period
    if frequency <= 0 or frequency > maximum:
        return None
    return frequency


def _frequency(runs, maximum):
    """Частота по пересечениям медианы цели; взгляд проверяется отдельно."""
    estimates = []
    for run in runs:
        target_f = _run_frequency(run, 1, maximum)
        gaze_f = _run_frequency(run, 2, maximum)
        if target_f is None or gaze_f is None:
            return None
        if abs(target_f - gaze_f) > 0.1 * min(target_f, gaze_f):
            return None
        estimates.append(0.5 * (target_f + gaze_f))
    if not estimates:
        return None
    if max(estimates) - min(estimates) > 0.1 * min(estimates):
        return None
    return fmean(estimates)


def _motion(runs, column):
    target_speed, gaze_speed, signed_target, signed_gaze = [], [], [], []
    target_length = gaze_length = 0.0
    accelerations = []
    for run in runs:
        previous_velocity = None
        for a, b in pairwise(run):
            dt = (b[0] - a[0]) / 1000
            tv, gv = (b[column] - a[column]) / dt, (b[2] - a[2]) / dt
            signed_target.append(tv)
            signed_gaze.append(gv)
            target_speed.append(abs(tv))
            gaze_speed.append(abs(gv))
            target_length += abs(b[column] - a[column])
            gaze_length += abs(b[2] - a[2])
            if previous_velocity is not None:
                accelerations.append((gv - previous_velocity) / dt)
            previous_velocity = gv
    return dict(mean_target_speed_px_s=_mean(target_speed),
                mean_gaze_speed_px_s=_mean(gaze_speed),
                max_target_speed_px_s=max(target_speed, default=None),
                max_gaze_speed_px_s=max(gaze_speed, default=None),
                velocity_correlation=_pearson(signed_target, signed_gaze),
                path_ratio=gaze_length / target_length if target_length else None,
                acceleration_rms_px_s2=sqrt(fmean(v * v for v in accelerations))
                if accelerations else None,
                target_motion_px=target_length, gaze_motion_px=gaze_length)


def _summary(rows, config):
    runs = _runs(rows, config["gap"])
    valid = [row for run in runs for row in run]
    metrics = {key: None for key in (
        "rmse_px", "mae_px", "max_error_px", "bias_px", "lag_ms", "gain",
        "correlation", "phase_lag_deg", "phase_lag_ms", "frequency_hz",
        "mean_target_speed_px_s", "mean_gaze_speed_px_s", "max_target_speed_px_s",
        "max_gaze_speed_px_s", "velocity_correlation", "path_ratio",
        "acceleration_rms_px_s2", "target_motion_px", "gaze_motion_px",
        "slowing_fraction", "slowing_px_s", "positive_speed_px_s",
        "negative_speed_px_s", "directional_asymmetry", "positive_error_px",
        "negative_error_px", "within_tolerance_pct")}
    metrics.update(samples=len(rows), valid_samples=len(valid),
                   valid_pct=100 * len(valid) / len(rows) if rows else None,
                   coverage_ms=sum(r[-1][0] - r[0][0] for r in runs))
    if not valid:
        return metrics
    errors = [g - target for _, target, g in valid]
    metrics.update(rmse_px=sqrt(fmean(e * e for e in errors)),
                   mae_px=fmean(abs(e) for e in errors),
                   max_error_px=max(abs(e) for e in errors), bias_px=fmean(errors),
                   within_tolerance_pct=100 * sum(abs(e) <= config["error"] for e in errors) / len(errors))
    sufficiently_long = [r for r in runs if len(r) >= 12 and r[-1][0] - r[0][0] >= 500]
    contiguous = [row for run in sufficiently_long for row in run]
    if contiguous:
        metrics["correlation"] = _pearson([r[1] for r in contiguous], [r[2] for r in contiguous])
        metrics["lag_ms"] = estimate_lag([r[0] for r in contiguous],
                                         [r[1] for r in contiguous], [r[2] for r in contiguous])
    metrics.update(_motion(runs, 1))
    frequency = _frequency(sufficiently_long, config["max_frequency"]) if sufficiently_long else None
    intervals = [b[0] - a[0] for r in runs for a, b in pairwise(r)]
    cadence = median(intervals) if intervals else None
    if frequency is not None and cadence and cadence * frequency <= 125:
        target_z = _phasor(contiguous, frequency)
        gaze_z = _phasor([(t, g, x) for t, x, g in contiguous], frequency)
        if target_z is not None and gaze_z is not None and abs(target_z) > 1e-9:
            phase = (degrees(atan2(target_z.imag, target_z.real)
                             - atan2(gaze_z.imag, gaze_z.real)) + 180) % 360 - 180
            metrics.update(frequency_hz=frequency, gain=abs(gaze_z) / abs(target_z),
                           phase_lag_deg=phase, phase_lag_ms=phase * 1000 / (360 * frequency))
    moving, slower, positive, negative, pos_error, neg_error = [], [], [], [], [], []
    for run in runs:
        for a, b in pairwise(run):
            dt = (b[0] - a[0]) / 1000
            tv, gv = (b[1] - a[1]) / dt, (b[2] - a[2]) / dt
            if abs(tv) > 0:
                moving.append((abs(tv), abs(gv)))
                if abs(gv) < abs(tv):
                    slower.append(abs(tv) - abs(gv))
            if tv > 0:
                positive.append(abs(gv))
                pos_error.append(abs(b[2] - b[1]))
            elif tv < 0:
                negative.append(abs(gv))
                neg_error.append(abs(b[2] - b[1]))
    metrics["slowing_fraction"] = len(slower) / len(moving) if moving else None
    # Среднее замедление учитывает только интервалы, где взгляд медленнее цели.
    metrics["slowing_px_s"] = fmean(slower) if slower else (0.0 if moving else None)
    p, n = _mean(positive), _mean(negative)
    metrics.update(positive_speed_px_s=p, negative_speed_px_s=n,
                   positive_error_px=_mean(pos_error), negative_error_px=_mean(neg_error))
    if p is not None and n is not None and p + n > 0:
        metrics["directional_asymmetry"] = (p - n) / (p + n)
    return metrics


def _joint(rows, config):
    # Пятиэлементный ряд нельзя отдавать в осевой _summary: там gaze — третье поле.
    result = {key: None for key in (
        "rmse_px", "mae_px", "max_error_px", "bias_px", "lag_ms", "gain",
        "correlation", "phase_lag_deg", "phase_lag_ms", "frequency_hz",
        "mean_target_speed_px_s", "mean_gaze_speed_px_s", "max_target_speed_px_s",
        "max_gaze_speed_px_s", "velocity_correlation", "path_ratio",
        "acceleration_rms_px_s2", "target_motion_px", "gaze_motion_px",
        "slowing_fraction", "slowing_px_s", "positive_speed_px_s",
        "negative_speed_px_s", "directional_asymmetry", "positive_error_px",
        "negative_error_px", "within_tolerance_pct")}
    valid = [r for r in rows if None not in r[1:]]
    result.update(samples=len(rows), valid_samples=len(valid),
                  valid_pct=100 * len(valid) / len(rows) if rows else None)
    if valid:
        errors = [hypot(gx - tx, gy - ty) for _, tx, ty, gx, gy in valid]
        result.update(rmse_px=sqrt(fmean(e * e for e in errors)), mae_px=fmean(errors),
                      max_error_px=max(errors),
                      within_tolerance_pct=100 * sum(e <= config["error"] for e in errors) / len(errors))
    speeds_t, speeds_g, slower = [], [], []
    length_t = length_g = 0.0
    for run in _runs([(r[0], r[1], r[3]) for r in rows], config["gap"]):
        lookup = {r[0]: r for r in rows}
        for a, b in pairwise(run):
            dt = (b[0] - a[0]) / 1000
            ra, rb = lookup[a[0]], lookup[b[0]]
            st = hypot(rb[1] - ra[1], rb[2] - ra[2])
            sg = hypot(rb[3] - ra[3], rb[4] - ra[4])
            length_t += st
            length_g += sg
            speeds_t.append(st / dt)
            speeds_g.append(sg / dt)
            if st > sg:
                slower.append((st - sg) / dt)
    result.update(mean_target_speed_px_s=_mean(speeds_t), mean_gaze_speed_px_s=_mean(speeds_g),
                  max_target_speed_px_s=max(speeds_t, default=None),
                  max_gaze_speed_px_s=max(speeds_g, default=None),
                  path_ratio=length_g / length_t if length_t else None,
                  target_motion_px=length_t if speeds_t else None,
                  gaze_motion_px=length_g if speeds_g else None,
                  slowing_fraction=len(slower) / len(speeds_t) if speeds_t else None,
                  slowing_px_s=fmean(slower) if slower else (0.0 if speeds_t else None),
                  velocity_correlation=_pearson(speeds_t, speeds_g))
    # Двумерная корреляция не сводится к среднему корреляций осей.
    return result


def _episodes(rows, config):
    """Потери закрывают наблюдение, не создают поведенческого восстановления."""
    events, losses = [], []
    for key, group in groupby(rows, key=lambda r: (r["block_id"], r["segment"])):
        active = None
        previous = None
        pending = None
        recovery = None
        last_valid = None
        loss = None
        for row in group:
            t = row["time_ms"]
            error = row["error_px"]
            gap = previous is not None and t - previous["time_ms"] > config["gap"]
            if not row.get("gaze_tracked") or gap:
                if active:
                    active.update(end_ms=last_valid, duration_ms=last_valid - active["time_ms"],
                                  recovery_ms=None, status="tracking_lost")
                    active = None
                if pending:
                    events.append(dict(event="pursuit_threshold_excursion", time_ms=pending,
                                       end_ms=last_valid, block_id=key[0], duration_ms=last_valid - pending,
                                       status="unconfirmed"))
                    pending = recovery = None
                if loss is None:
                    loss = dict(event="tracking_loss", time_ms=t if error is None else previous["time_ms"],
                                block_id=key[0], segment=key[1], reason="invalid_gaze" if error is None else "gap")
                previous = row
                continue
            if loss is not None:
                loss.update(end_ms=t, duration_ms=t - loss["time_ms"])
                losses.append(loss)
                loss = None
            last_valid = t
            if error is None:
                # Взгляд есть, цели нет: это не пропуск трекинга и не восстановление.
                previous = row
                continue
            if active is not None:
                if error <= config["error"]:
                    if recovery is None:
                        recovery = t
                    if t - recovery >= config["hold"] and row["valid_run_samples"] >= 2:
                        active.update(end_ms=recovery, duration_ms=recovery - active["time_ms"],
                                      recovery_ms=recovery - active["time_ms"], status="recovered")
                        active = recovery = None
                else:
                    recovery = None
            elif error > config["error"]:
                if pending is None:
                    pending = t
                if t - pending >= config["hold"] and row["valid_run_samples"] >= 2:
                    active = dict(event="pursuit_break", time_ms=pending, block_id=key[0],
                                  segment=key[1], threshold_px=config["error"])
                    events.append(active)
                    pending = None
            else:
                if pending is not None:
                    events.append(dict(event="pursuit_threshold_excursion", time_ms=pending,
                                       end_ms=t, block_id=key[0], duration_ms=t - pending,
                                       status="short"))
                pending = None
            previous = row
        end = last_valid
        if active:
            active.update(end_ms=end, duration_ms=end - active["time_ms"] if end is not None else None,
                          recovery_ms=None, status="censored")
        if pending:
            events.append(dict(event="pursuit_threshold_excursion", time_ms=pending, end_ms=end,
                               block_id=key[0], duration_ms=end - pending if end is not None else None,
                               status="unconfirmed"))
        if loss is not None:
            loss.update(end_ms=None, duration_ms=None)
            losses.append(loss)
    return events, losses


def _last(rows, times, t):
    index = bisect_right(times, t) - 1
    return rows[index] if index >= 0 else None


def _target_stream(trial, notes):
    name = trial["name"]
    display = trial.get("display") or []
    stimulus = trial.get("stimulus") or []
    physics = trial.get("physics") or []
    if display:
        sample = display[0]
        if "object_x" in sample or "object_y" in sample:
            notes.append("Цель слежения — показанный объект display.object_x/object_y.")
            return display, "object_x", "object_y", "display"
        if "x" in sample or "y" in sample:
            notes.append("Цель слежения — display.x/y.")
            return display, "x", "y", "display"
    if name == "carriage":
        if physics:
            notes.append("display пуст: использована physics объекта. Задержки предъявления "
                         "по этим данным измерить нельзя.")
            return physics, "object_x", "object_y", "physics"
        return [], None, None, None
    if stimulus:
        notes.append("Цель слежения — stimulus.x/y: поток display отсутствует.")
        return stimulus, "x", "y", "stimulus"
    return [], None, None, None


def _series(trial, notes, config):
    gaze = trial.get("gaze") or []
    stream, xkey, ykey, source = _target_stream(trial, notes)
    if not stream or not gaze:
        notes.append("Нет потока цели или взгляда: показатели слежения не вычислены.")
        return [], source
    times = [r["time_ms"] for r in stream]
    pauses = sorted(e["time_ms"] for e in trial.get("events") or []
                    if e.get("event") in ("pause", "resume"))
    result = []
    valid_count = 0
    previous = None
    for sample in gaze:
        t = sample["time_ms"]
        target = _last(stream, times, t)
        gx, gy = _get(sample, "gaze_x"), _get(sample, "gaze_y")
        valid = bool(sample.get("gaze_valid")) and not sample.get("blink") and gx is not None and gy is not None
        tx = ty = None
        if target is not None and target.get("block_id") == sample.get("block_id"):
            tx, ty = _get(target, xkey), _get(target, ykey)
            # После паузы или чрезмерно старого кадра предъявление не продолжается бесконечно.
            age = t - target["time_ms"]
            cut = bisect_right(pauses, t)
            if age < 0 or age > config["gap"] or (cut and pauses[cut - 1] > target["time_ms"]):
                tx = ty = None
            if source == "stimulus" and target.get("kind") not in (None, "pursuit"):
                tx = ty = None
        paired = valid and tx is not None and ty is not None
        if not valid:
            gx = gy = None
        if (previous is None or previous["block_id"] != sample.get("block_id")
                or previous["segment"] != sample.get("segment") or not paired
                or t - previous["time_ms"] > config["gap"]):
            valid_count = 0
        if paired:
            valid_count += 1
        row = dict(time_ms=t, block_id=sample.get("block_id"), segment=sample.get("segment"),
                   target_x=tx, target_y=ty, gaze_x=gx if valid else None, gaze_y=gy if valid else None,
                   error_px=hypot(gx - tx, gy - ty) if paired else None,
                   error_x_px=gx - tx if paired else None, error_y_px=gy - ty if paired else None,
                   gaze_tracked=valid, target_source=source, valid_run_samples=valid_count)
        result.append(row)
        previous = row
    return result, source


def _flat(prefix, metrics):
    return {prefix + key: value for key, value in metrics.items()}


def _config(trial):
    meta = trial.get("meta") or {}
    analysis = meta.get("analysis") or {}
    width, height = _number(meta.get("width")), _number(meta.get("height"))
    diagonal = hypot(width, height) if width and height and width > 0 and height > 0 else None
    def setting(name, default, positive=True):
        value = _number(analysis.get(name))
        if value is None:
            return default
        if not isfinite(value) or (positive and value <= 0):
            raise ValueError(f"Некорректный технический параметр {name}")
        return value
    error = setting("pursuit_error_px", max(1.0, 0.05 * diagonal) if diagonal else None)
    reaction = setting("pursuit_reaction_px", max(1.0, 0.01 * diagonal) if diagonal else None)
    if error is None or reaction is None:
        raise ValueError("Для порогов в пикселях нужны width/height либо явные pursuit_error_px и pursuit_reaction_px")
    return dict(gap=setting("gaze_gap_ms", 150.0), error=error,
                hold=setting("pursuit_hold_ms", 100.0), reaction=reaction,
                stabilize=setting("pursuit_stabilize_ms", 200.0),
                reaction_window=setting("pursuit_reaction_window_ms", 2000.0),
                control_delta=setting("pursuit_control_delta", 0.1),
                max_frequency=setting("pursuit_max_frequency_hz", 4.0))


def _hand_reactions(controls, start, stop, baseline, config):
    result = {}
    for hand in ("left", "right"):
        before = baseline.get(hand, (0.0, 0.0))
        found = None
        latency = None
        applied = None
        for row in controls:
            t = _get(row, "input_received_time_ms")
            if t is None:
                t = _get(row, "time_ms")
            if row.get("hand") != hand or t is None or not start < t <= stop:
                continue
            x, y = _get(row, "x"), _get(row, "y")
            if x is None or y is None:
                continue
            magnitude = hypot(x, y)
            changed = hypot(x - before[0], y - before[1])
            onset = magnitude > 0 and (hypot(*before) == 0 or changed >= config["control_delta"])
            before = x, y
            if onset:
                found = t
                latency = _get(row, "input_latency_ms")
                applied = _get(row, "input_applied_time_ms")
                break
        result[hand] = dict(reaction_ms=found - start if found is not None else None,
                            time_ms=found, input_latency_ms=latency,
                            applied_time_ms=applied,
                            applied_reaction_ms=applied - start if applied is not None else None)
    return result


def _carriage_events(trial, series, config, notes):
    physics = sorted(trial.get("physics") or [], key=lambda r: r["time_ms"])
    if not physics:
        return [], []
    controls = sorted(trial.get("controls") or [], key=lambda r: (
        _get(r, "input_received_time_ms") if _get(r, "input_received_time_ms") is not None
        else r["time_ms"]))
    display = sorted(trial.get("display") or [], key=lambda r: r["time_ms"])
    stream = display or physics
    stream_times = [r["time_ms"] for r in stream]
    gaze = sorted(series, key=lambda r: r["time_ms"])
    pauses = sorted(e["time_ms"] for e in trial.get("events") or [] if e.get("event") == "pause")
    impulses = []
    previous_id = 0
    previous_block = None
    for row in physics:
        current = row.get("disturbance_id") or 0
        if row.get("block_id") != previous_block:
            previous_id = 0
        if current and current != previous_id:
            impulses.append(row)
        previous_id, previous_block = current, row.get("block_id")
    events, summaries = [], []
    control_times = [(_get(r, "input_received_time_ms") if _get(r, "input_received_time_ms") is not None
                      else r["time_ms"]) for r in controls]
    for index, pulse in enumerate(impulses):
        start, block = pulse["time_ms"], pulse["block_id"]
        stop = start + config["reaction_window"]
        later = [r["time_ms"] for r in physics if r["time_ms"] > start
                 and (r.get("block_id") != block or
                      ((r.get("disturbance_id") or 0) not in (0, pulse.get("disturbance_id"))))]
        if later:
            stop = min(stop, min(later))
        cuts = [t for t in pauses if start < t <= stop]
        if cuts:
            stop = min(stop, min(cuts))
        block_rows = [r for r in physics if r.get("block_id") == block and start <= r["time_ms"] <= stop]
        before_object = _last(stream, stream_times, start)
        ox = _get(before_object or {}, "object_x")
        oy = _get(before_object or {}, "object_y")
        deviation = None
        if ox is not None and oy is not None:
            for row in stream:
                t = row["time_ms"]
                if not start < t <= stop or row.get("block_id") != block:
                    continue
                x, y = _get(row, "object_x"), _get(row, "object_y")
                if x is not None and y is not None and hypot(x - ox, y - oy) >= config["reaction"]:
                    deviation = t
                    break
        before_gaze = [r for r in gaze if r["block_id"] == block and r["time_ms"] <= start
                       and r["gaze_x"] is not None and start - r["time_ms"] <= config["gap"]]
        gaze_change = None
        if before_gaze:
            base = before_gaze[-1]
            for row in gaze:
                if row["block_id"] != block or not start < row["time_ms"] <= stop:
                    continue
                if row["gaze_x"] is None:
                    continue
                if hypot(row["gaze_x"] - base["gaze_x"], row["gaze_y"] - base["gaze_y"]) >= config["reaction"]:
                    gaze_change = row["time_ms"]
                    break
        baseline = {}
        last_indices = {}
        for j, t in enumerate(control_times):
            if t <= start:
                last_indices[controls[j].get("hand")] = j
        for hand, j in last_indices.items():
            x, y = _get(controls[j], "x"), _get(controls[j], "y")
            if x is not None and y is not None:
                baseline[hand] = x, y
        hands = _hand_reactions(controls, start, stop, baseline, config)
        # Возврат существует только после наблюдаемого выхода из зазора.
        outside = returned = stable = None
        since = None
        for row in block_rows:
            if row["time_ms"] <= start:
                continue
            inside = row.get("object_inside")
            if inside is False and outside is None:
                outside = row["time_ms"]
            if outside is not None and inside is True and returned is None:
                returned, since = row["time_ms"], row["time_ms"]
            if returned is not None:
                if inside is not True:
                    since = None
                    returned = None
                elif since is not None and row["time_ms"] - since >= config["stabilize"]:
                    stable = row["time_ms"]
                    break
        sequence = [("impulse", start)]
        if display:
            shown = next((r["time_ms"] for r in display if r["time_ms"] >= start
                          and r.get("block_id") == block), None)
            if shown is not None and shown <= stop:
                sequence.append(("display_after_impulse", shown))
        for label, t in (("object_deviation", deviation), ("gaze_change", gaze_change),
                         ("left_hand", hands["left"]["time_ms"]),
                         ("right_hand", hands["right"]["time_ms"]),
                         ("return", returned), ("stabilization", stable)):
            if t is not None:
                sequence.append((label, t))
        sequence.sort(key=lambda item: item[1])
        order = 0
        previous_time = None
        ordered = []
        for label, t in sequence:
            if previous_time is None or t != previous_time:
                order += 1
            ordered.append(dict(event=label, time_ms=t, order=order))
            previous_time = t
        first_display = next((t for label, t in sequence if label == "display_after_impulse"), None)
        summary = dict(
            event="carriage_disturbance", time_ms=start, block_id=block,
            disturbance_id=pulse.get("disturbance_id"), search_end_ms=stop,
            object_deviation_ms=deviation - start if deviation is not None else None,
            gaze_change_ms=gaze_change - start if gaze_change is not None else None,
            left_reaction_ms=hands["left"]["reaction_ms"], right_reaction_ms=hands["right"]["reaction_ms"],
            right_minus_left_ms=(hands["right"]["time_ms"] - hands["left"]["time_ms"])
            if hands["left"]["time_ms"] is not None and hands["right"]["time_ms"] is not None else None,
            recovery_from_impulse_ms=stable - start if stable is not None else None,
            left_applied_reaction_ms=hands["left"]["applied_reaction_ms"],
            right_applied_reaction_ms=hands["right"]["applied_reaction_ms"],
            left_input_latency_ms=hands["left"]["input_latency_ms"],
            right_input_latency_ms=hands["right"]["input_latency_ms"],
            left_gaze_delta_ms=(hands["left"]["time_ms"] - gaze_change)
            if hands["left"]["time_ms"] is not None and gaze_change is not None else None,
            right_gaze_delta_ms=(hands["right"]["time_ms"] - gaze_change)
            if hands["right"]["time_ms"] is not None and gaze_change is not None else None,
            display_observation_ms=first_display - start if first_display is not None else None,
            gaze_after_display_ms=gaze_change - first_display
            if gaze_change is not None and first_display is not None else None,
            return_ms=returned - outside if returned is not None and outside is not None else None,
            stabilization_ms=stable - returned if stable is not None and returned is not None else None,
            sequence=ordered,
        )
        # Реакция наблюдается приложением, задержка устройства до приёма неизвестна.
        events.append(summary)
        summaries.append(summary)
    if impulses and not display:
        notes.append("Время display не записано: задержка показа после импульса равна None.")
    notes.append("Задержки рук отсчитаны от времени приёма приложением; input_latency_ms "
                 "описывает только ожидание применения команды. Задержка устройства до приёма неизвестна.")
    return events, summaries


def analyze_pursuit(trial):
    """Слежение pursuit/carriage; остальные пробы возвращают пустой словарь.

    metrics содержит rmse_px, mae_px, lag_ms, gain и раздельные *_x/*_y.
    В series сохраняются невалидные отсчёты с None. events — срывы и эпизоды
    каретки; tracking_losses перечисляет пропуски отдельно. Вход не мутируется.
    """
    if not isinstance(trial, dict) or trial.get("name") not in ("pursuit", "carriage"):
        return {}
    notes = []
    config = _config(trial)
    series, source = _series(trial, notes, config)
    metrics = {}
    axes = {}
    for axis, target, gaze in (("x", "target_x", "gaze_x"), ("y", "target_y", "gaze_y")):
        # Неподвижная ось не получает искусственную оценку слежения.
        rows = [(r["time_ms"], r[target], r[gaze]) for r in series]
        axes[axis] = _summary(rows, config)
        metrics.update(_flat(axis + "_", axes[axis]))
    joint_rows = [(r["time_ms"], r["target_x"], r["target_y"], r["gaze_x"], r["gaze_y"])
                  for r in series]
    joint = _joint(joint_rows, config)
    metrics.update(joint)
    if trial["name"] == "pursuit":
        # Фаза двух разных скоростей не имеет общей интерпретации.
        for block in sorted({s["block_id"] for s in series}):
            rows = [s for s in series if s["block_id"] == block]
            for axis in ("x", "y"):
                coords = [(s["time_ms"], s["target_" + axis], s["gaze_" + axis]) for s in rows]
                if len({target for _, target, _ in coords if target is not None}) < 2:
                    continue
                values = _summary(coords, config)
                for key in ("rmse_px", "lag_ms", "gain", "phase_lag_deg", "correlation"):
                    metrics[f"block_{block}_{axis}_{key}"] = values[key]
    # Совместный лаг по основной движущейся оси допустим только если вторая почти неподвижна.
    moving = [axis for axis in ("x", "y") if (axes[axis].get("target_motion_px") or 0) > 0]
    if len(moving) == 1:
        axis = axes[moving[0]]
        for key in ("lag_ms", "gain", "correlation", "phase_lag_deg", "phase_lag_ms",
                    "frequency_hz", "directional_asymmetry"):
            metrics[key] = axis[key]
    else:
        metrics["lag_ms"] = None
        metrics["gain"] = None
        metrics["correlation"] = None
    breaks, losses = _episodes(series, config)
    durations = [e["duration_ms"] for e in breaks if e.get("event") == "pursuit_break"
                 and e.get("duration_ms") is not None]
    recovered = [e["recovery_ms"] for e in breaks if e.get("recovery_ms") is not None]
    metrics.update(break_count=sum(e.get("event") == "pursuit_break" for e in breaks),
                   recovered_break_count=len(recovered),
                   mean_break_ms=_mean(durations), max_break_ms=max(durations, default=None),
                   mean_recovery_ms=_mean(recovered), tracking_loss_count=len(losses),
                   tracking_loss_ms=sum(e["duration_ms"] for e in losses if e["duration_ms"] is not None)
                   if any(e["duration_ms"] is not None for e in losses) else None)
    events = list(breaks)
    if not any(row["error_px"] is not None for row in series):
        metrics.update(break_count=None, recovered_break_count=None)
    if not series:
        metrics["tracking_loss_count"] = None
    disturbance_summaries = []
    if trial["name"] == "carriage":
        carriage_events, disturbance_summaries = _carriage_events(trial, series, config, notes)
        events.extend(carriage_events)
        for key in ("object_deviation_ms", "gaze_change_ms", "left_reaction_ms", "right_reaction_ms",
                    "left_applied_reaction_ms", "right_applied_reaction_ms", "return_ms",
                    "stabilization_ms", "display_observation_ms", "gaze_after_display_ms",
                    "left_gaze_delta_ms", "right_gaze_delta_ms", "right_minus_left_ms",
                    "recovery_from_impulse_ms"):
            metrics[key] = _mean([e[key] for e in disturbance_summaries])
        metrics["disturbance_count"] = len(disturbance_summaries)
    notes.append(f"Источник цели: {source or 'нет данных'}. Допуск срыва {config['error']:g} пкс, "
                 f"удержание {config['hold']:g} мс; разрыв трекинга {config['gap']:g} мс.")
    notes.append("Лаг положителен при отставании взгляда и отрицателен при опережении. "
                 "Неоднозначный или слабый максимум возвращает None. Двумерный общий лаг "
                 "не определён, если движутся обе оси: используйте x_lag_ms и y_lag_ms.")
    notes.append("Пропуски трекинга не считаются срывами и не восстанавливаются интерполяцией. "
                 "Саккады и намерения из этих показателей не выводятся.")
    thresholds = dict(gaze_gap_ms=config["gap"], pursuit_error_px=config["error"],
                      pursuit_hold_ms=config["hold"], pursuit_reaction_px=config["reaction"],
                      pursuit_stabilize_ms=config["stabilize"],
                      pursuit_reaction_window_ms=config["reaction_window"],
                      pursuit_control_delta=config["control_delta"],
                      pursuit_max_frequency_hz=config["max_frequency"])
    return dict(metrics=metrics, series=series, events=events, notes=notes,
                tracking_losses=losses, disturbances=disturbance_summaries,
                thresholds=thresholds, axes=axes, target_source=source)
