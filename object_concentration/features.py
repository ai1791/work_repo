"""Глазные признаки за окно и правило усталости без нейросети.

Один расчёт для веб-камеры и Tobii. Пороги саккады, моргания и PERCLOS — константы.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WINDOW_SECONDS = 10.0
SAMPLE_HZ = 30
FEATURE_NAMES = (
    "gaze_speed",
    "fixation_duration_s",
    "saccade_rate",
    "gaze_dispersion",
    "blink_rate",
    "blink_duration_s",
    "eye_openness",
    "low_open_ratio",
    "pupil_z",
    "pupil_z_velocity",
    "invalid_ratio",
)
BLINK_TIRED_S = 0.4  # длинное моргание: при сонливости моргания часто длиннее 300–500 мс
PERCLOS_TIRED = 0.15  # доля времени с сильно прикрытым глазом; порядок PERCLOS при начале сонливости
LOW_OPEN = 0.2
# Саккада — скорость выше порога, в единицах x/y этого ряда за секунду.
# На шкале около 0..1 порог выше дрожания фиксации и ниже явного скачка.
SACCADE_SPEED = 1.5

_MAD_SIGMA = 1.4826


@dataclass(frozen=True)
class EyeSample:
    t: float  # секунды
    x: float | None
    y: float | None
    valid: bool
    openness: float | None  # 0 закрыт .. 1 открыт
    pupil: float | None  # сырые единицы источника
    blink: bool | None


def baseline_pupil(samples: list[EyeSample], seconds: float = 30.0) -> float | None:
    """Медиана зрачка за первые `seconds` от метки времени первого сэмпла.
    None, если валидных конечных pupil меньше 5."""
    if not samples or not math.isfinite(samples[0].t):
        return None
    t0 = samples[0].t
    limit = t0 + seconds
    values = [
        float(sample.pupil)
        for sample in samples
        if t0 <= sample.t <= limit and sample.pupil is not None and math.isfinite(sample.pupil)
    ]
    if len(values) < 5:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def window_features(samples: list[EyeSample], baseline: float | None) -> np.ndarray | None:
    """Вектор последних WINDOW_SECONDS, ряд внутри окна пересчитан на SAMPLE_HZ.
    None, если метка времени последнего минус метка первого сэмпла в этом хвосте < WINDOW_SECONDS - 1e-6.
    Бери хвост от (последний t - WINDOW_SECONDS) до последнего t включительно.
    shape (11,) dtype float64, порядок FEATURE_NAMES.
    pupil_z и pupil_z_velocity = nan, если baseline is None или в окне нет конечного pupil.
    Остальные компоненты конечные. Пустой канал даёт 0, кроме pupil_*.
    invalid_ratio — доля отсчётов окна с valid=False."""
    series = _resampled_window(samples)
    if series is None:
        return None
    grid, rows = series
    speeds, kinds = _speeds(grid, rows)
    durations = _blink_durations(rows)
    known_open = [sample.openness for sample in rows if _finite(sample.openness)]
    pupils = [(sample.t, float(sample.pupil)) for sample in rows if _finite(sample.pupil)]
    pupil_z, pupil_velocity = _pupil_scores(pupils, baseline)
    finite_speeds = [speed for speed in speeds if math.isfinite(speed)]
    xy = [
        (float(sample.x), float(sample.y))
        for sample in rows
        if sample.valid and _finite(sample.x) and _finite(sample.y)
    ]
    dispersion = 0.5 * (_std([item[0] for item in xy]) + _std([item[1] for item in xy])) if xy else 0.0
    values = {
        "gaze_speed": float(np.mean(finite_speeds)) if finite_speeds else 0.0,
        "fixation_duration_s": _last_fixation_duration(kinds),
        "saccade_rate": _saccade_count(kinds) / WINDOW_SECONDS,
        "gaze_dispersion": dispersion,
        "blink_rate": len(durations) / WINDOW_SECONDS,
        "blink_duration_s": float(np.median(np.asarray(durations, dtype=np.float64))) if durations else 0.0,
        "eye_openness": float(np.mean(known_open)) if known_open else 0.0,
        "low_open_ratio": (
            sum(1 for value in known_open if value < LOW_OPEN) / len(known_open) if known_open else 0.0
        ),
        "pupil_z": pupil_z,
        "pupil_z_velocity": pupil_velocity,
        "invalid_ratio": sum(1 for sample in rows if not sample.valid) / len(rows),
    }
    return np.asarray([values[name] for name in FEATURE_NAMES], dtype=np.float64)


def fatigue_flag(samples: list[EyeSample]) -> bool | None:
    """По тому же последнему окну 10 с.
    None, если нельзя оценить и длительность моргания, и открытость
    (нет ни одного конечного openness, и нет ни одного blink is not None, и открытость не из чего вывести).
    True, если медианная длительность моргания >= BLINK_TIRED_S
    или доля времени с openness < LOW_OPEN >= PERCLOS_TIRED.
    Иначе False. Короткое окно (< 10 с) — None."""
    series = _resampled_window(samples)
    if series is None:
        return None
    _grid, rows = series
    has_open = any(_finite(sample.openness) for sample in rows)
    has_blink = any(sample.blink is not None for sample in rows)
    if not has_open and not has_blink:
        return None
    durations = _blink_durations(rows)
    long_blink = False
    if durations:
        long_blink = float(np.median(np.asarray(durations, dtype=np.float64))) >= BLINK_TIRED_S
    perclos = False
    if has_open:
        known = [float(sample.openness) for sample in rows if _finite(sample.openness)]
        perclos = (sum(1 for value in known if value < LOW_OPEN) / len(known)) >= PERCLOS_TIRED
    return long_blink or perclos


def _resampled_window(samples: list[EyeSample]) -> tuple[np.ndarray, list[EyeSample]] | None:
    ordered = sorted(
        (sample for sample in samples if math.isfinite(sample.t)),
        key=lambda sample: sample.t,
    )
    if not ordered:
        return None
    t_end = ordered[-1].t
    t_start = t_end - WINDOW_SECONDS
    tail = [sample for sample in ordered if sample.t >= t_start - 1e-9]
    if not tail or t_end - tail[0].t < WINDOW_SECONDS - 1e-6:
        return None
    count = int(round(WINDOW_SECONDS * SAMPLE_HZ)) + 1
    grid = np.linspace(t_start, t_end, count, dtype=np.float64)
    times = np.asarray([sample.t for sample in tail], dtype=np.float64)
    rows = [_at_grid(tail, times, float(moment)) for moment in grid]
    return grid, rows


def _at_grid(tail: list[EyeSample], times: np.ndarray, moment: float) -> EyeSample:
    index = _nearest(times, moment)
    if index is None:
        return EyeSample(moment, None, None, False, None, None, None)
    source = tail[index]
    return EyeSample(
        moment,
        source.x,
        source.y,
        source.valid,
        source.openness,
        source.pupil,
        source.blink,
    )


def _nearest(times: np.ndarray, moment: float) -> int | None:
    if times.size == 0:
        return None
    cursor = int(np.searchsorted(times, moment, side="left"))
    best: int | None = None
    best_distance = None
    for candidate in (cursor - 1, cursor):
        if candidate < 0 or candidate >= times.size:
            continue
        distance = abs(float(times[candidate]) - moment)
        if best is None or distance < best_distance or (
            best_distance is not None and distance == best_distance and candidate > best
        ):
            best = candidate
            best_distance = distance
    if best is None or best_distance is None:
        return None
    if best_distance > (0.5 / SAMPLE_HZ) + 1e-8:
        return None
    return best


def _speeds(grid: np.ndarray, rows: list[EyeSample]) -> tuple[list[float], list[str]]:
    speeds: list[float] = []
    kinds: list[str] = []
    for index in range(len(rows) - 1):
        left, right = rows[index], rows[index + 1]
        dt = float(grid[index + 1] - grid[index])
        if (
            dt <= 0
            or not left.valid
            or not right.valid
            or not _finite(left.x)
            or not _finite(left.y)
            or not _finite(right.x)
            or not _finite(right.y)
        ):
            speeds.append(float("nan"))
            kinds.append("gap")
            continue
        speed = math.hypot(float(right.x) - float(left.x), float(right.y) - float(left.y)) / dt
        speeds.append(speed)
        kinds.append("saccade" if speed > SACCADE_SPEED else "fixation")
    return speeds, kinds


def _last_fixation_duration(kinds: list[str]) -> float:
    end = None
    for index in range(len(kinds) - 1, -1, -1):
        if kinds[index] == "fixation":
            end = index
            break
    if end is None:
        return 0.0
    start = end
    while start > 0 and kinds[start - 1] == "fixation":
        start -= 1
    return (end + 1 - start) / SAMPLE_HZ


def _saccade_count(kinds: list[str]) -> int:
    count = 0
    previous = ""
    for kind in kinds:
        if kind == "saccade" and previous != "saccade":
            count += 1
        previous = kind
    return count


def _is_blink(sample: EyeSample) -> bool:
    if sample.blink is not None:
        return bool(sample.blink)
    if _finite(sample.openness):
        return float(sample.openness) < LOW_OPEN
    return False


def _blink_durations(rows: list[EyeSample]) -> list[float]:
    durations: list[float] = []
    start: int | None = None
    for index, sample in enumerate(rows):
        if _is_blink(sample):
            if start is None:
                start = index
            continue
        if start is not None:
            durations.append(_blink_seconds(index - start))
            start = None
    if start is not None:
        durations.append(_blink_seconds(len(rows) - start))
    return durations


def _blink_seconds(count: int) -> float:
    if count <= 0:
        return 0.0
    return min(count / SAMPLE_HZ, WINDOW_SECONDS)


def _pupil_scores(
    pupils: list[tuple[float, float]],
    baseline: float | None,
) -> tuple[float, float]:
    missing = float("nan")
    if baseline is None or not pupils or not math.isfinite(baseline):
        return missing, missing
    values = np.asarray([value for _time, value in pupils], dtype=np.float64)
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = max(abs(float(baseline)), 1e-6) if mad == 0.0 else mad * _MAD_SIGMA
    pupil_z = (center - float(baseline)) / scale
    if len(pupils) < 2:
        return pupil_z, missing
    times = np.asarray([time for time, _value in pupils], dtype=np.float64)
    slope = _slope(times, values)
    if slope is None:
        return pupil_z, missing
    return pupil_z, slope / scale


def _slope(times: np.ndarray, values: np.ndarray) -> float | None:
    if times.size < 2:
        return None
    t_mean = float(times.mean())
    v_mean = float(values.mean())
    variance = float(np.sum((times - t_mean) ** 2))
    if variance <= 1e-18:
        return None
    return float(np.sum((times - t_mean) * (values - v_mean)) / variance)


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    array = np.asarray(values, dtype=np.float64)
    centered = array - float(array.mean())
    variance = float(np.dot(centered, centered) / array.size)
    if variance <= 1e-18:
        return 0.0
    return math.sqrt(variance)


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)
