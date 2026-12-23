"""Описательный анализ непрерывных измерений, без частотных полос по диагнозам.

``spectrum(t_ms, x)`` выбирает самый длинный по времени пригодный фрагмент
(сначала переменные от 64 точек); start_ms/end_ms, samples, fragments описывают
выбор. Границы: нечисловой отсчёт, dt <= 0 или dt > 1.8 медианы положительных
интервалов, смена блока/сегмента и пауза. Ничего по разные стороны не склеиваем.
mean, rms = sqrt(mean(x²)), std, peak_to_peak и slope_per_s — до удаления
линейного тренда МНК. Далее регулярная сетка с шагом не меньше среднего и
медианного dt (линейная интерполяция только внутри фрагмента). autocorrelation
= sum(x[i] x[i+k])/sum(x²), до половины длины. Частоты от 0 до fs/2.

frequency_hz/power — односторонняя PSD Welch (ед.²/Гц), spectrogram.power —
|STFT|² в тех же единицах. Окно Hann в четверть записи с 50% перекрытием,
без дополнения краёв. fft.amplitude = 2|FFT(w*x)|/sum(w) (без удвоения DC
и Найквиста). peaks — до восьми локальных максимумов FFT, width_hz — ширина
главного пика мощности на половине выступа. entropy = -sum(p ln p)/ln M,
p — доли мощности Welch без DC. При СКО dt > 5% среднего дополнительно
lomb_scargle на исходных временах: нормированная периодограмма на сетке FFT
(для длинных записей разреженная сетка плюс окрестности сильнейших пиков).
Уточнение частоты — максимум объяснённой энергии на исходных временах в
пределах одного бина; amplitude = hypot(a,b) модели a cos + b sin + тренд.

quality: для выдачи dominant_hz и amplitude нужны >=64 точки, >=4 периода,
доля объяснённой энергии >= max(0.15, 2 ln(1000 N)/N) и stability >=0.75.
Второй член — запас на выбор лучшего из N бинов для короткого белого шума
(экспоненциальная аппроксимация хвоста, не p-значение). snr_db = 10 lg(Eгарм/Eостатка),
остаток включает другие компоненты; stability = |mean(z)|²/mean(|z|²),
z — комплексная амплитуда на общей частоте в окнах STFT с общей точкой
отсчёта фазы. Пороги технические, не критерии значимости или патологии.
Массивы прорежены после вычислений, не предназначены для интегрирования PSD.

``analyze_spectra(trial, motor)``: role описывает происхождение канала.
В meta.equipment.background можно передать словарь {имя: результат spectrum}
из отдельной пробы equipment. matches отмечает совпадения с фоном и стимулами
с точностью до разрешения; independent_hz исключает эти совпадения, но не
доказывает независимость. pairs['A:B'] — общий непрерывный интервал, лаг >0
при запаздывании B; phase_rad = arg(mean(conj(A)*B)), coherence =
|mean(conj(A)*B)|²/(mean(|A|²) mean(|B|²)) по окнам STFT. Периодические
лаги неоднозначны, корреляция и когерентность не устанавливают причинность.
Для слабого максимума (корреляция² < 2 ln(1000 N)/N) lag_ms не выдаётся.
"""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal


_MIN = 64


@dataclass
class _Run:
    t: np.ndarray
    x: np.ndarray
    block: int | None = None

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0])

    @property
    def dt(self):
        return max(float(np.median(np.diff(self.t))), self.duration / (len(self.t) - 1))


def _runs(t, x, cuts=None, blocks=None):
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    if t.ndim != 1 or t.shape != x.shape:
        raise ValueError("Ожидались два одномерных ряда одинаковой длины")
    valid = np.isfinite(t) & np.isfinite(x)
    with np.errstate(invalid="ignore"):
        dt = np.diff(t)
    linked = valid[1:] & valid[:-1] & (dt > 0)
    if cuts is not None:
        linked &= ~cuts
    if linked.any():
        linked &= dt <= 1.8 * np.median(dt[linked])
    starts = np.flatnonzero(valid & ~np.r_[False, linked]) if len(t) else []
    ends = np.flatnonzero(valid & ~np.r_[linked, False]) + 1 if len(t) else []
    return [_Run(t[a:b], x[a:b], None if blocks is None else int(blocks[a]))
            for a, b in zip(starts, ends)]


def _select(runs):
    return max(runs, key=lambda r: (len(r.t) >= _MIN and np.ptp(r.x) > 0,
                                    len(r.t) >= _MIN, r.duration), default=None)


def _indices(size, limit, important=()):
    """Сохраняем концы диапазона и выделенные пики."""
    if size <= limit:
        return np.arange(size)
    return np.union1d(np.linspace(0, size - 1, limit - len(important), dtype=int),
                      np.asarray(important, dtype=int))


def _trend(t, x):
    centered = t - t.mean()
    slope = np.sum(centered * (x - x.mean())) / np.sum(centered ** 2) if len(t) > 1 else 0.
    return x - x.mean() - slope * centered, float(slope)


def _windows(x, fs):
    size = len(x) // 4
    return signal.stft(x, fs, window="hann", nperseg=size, noverlap=size // 2,
                       boundary=None, padded=False, scaling="psd")


def _lomb(t, x, freq, peaks):
    # Ограничиваем и число пар (отсчёт, частота), и пиковый размер матриц SciPy.
    near = (peaks[:, None] + np.arange(-2, 3)).ravel()
    near = near[(near > 0) & (near < len(freq))]
    budget = max(64, min(384, 1_500_000 // len(t)))
    bins = _indices(len(freq) - 1, budget, near - 1) + 1
    power = np.concatenate([
        signal.lombscargle(t, x, 2 * np.pi * freq[part], normalize=True)
        for part in np.array_split(bins, (len(bins) + 31) // 32)
    ])
    return dict(frequency_hz=freq[bins].tolist(), power=power.tolist()), bins[np.argmax(power)]


def _fit(t, x, center, step, upper):
    """МНК на исходной оси времени; тренд устраняем и из базисных функций."""
    def fit(f):
        angle = 2 * np.pi * f * t
        c, _ = _trend(t, np.cos(angle))
        s, _ = _trend(t, np.sin(angle))
        basis = np.column_stack((c, s))
        coeff = np.linalg.lstsq(basis, x, rcond=None)[0]
        return float(np.sum((x - coeff[0] * c - coeff[1] * s) ** 2)), np.hypot(*coeff)

    bounds = max(step, center - step), min(upper, center + step)
    best = optimize.minimize_scalar(lambda f: fit(f)[0], bounds=bounds, method="bounded",
                                    options={"xatol": step * 1e-6})
    error, amplitude = fit(best.x)
    residual = float(np.clip(error / np.sum(x ** 2), 0, 1))
    return float(best.x), float(amplitude), residual


def _noise_floor(n):
    return 2 * np.log(1000 * n) / n


def _stability(t, x, f):
    n = len(x) // 4
    z = x * np.exp(-2j * np.pi * f * t)
    windows = np.lib.stride_tricks.sliding_window_view(z, n)[::n - n // 2]
    coeff = np.sum(windows * signal.windows.hann(n, sym=False), axis=1)
    energy = np.mean(abs(coeff) ** 2)
    return float(min(1., abs(np.mean(coeff)) ** 2 / energy)) if energy else 0.


def _spectrum(runs):
    result = dict(frequency_hz=[], power=[], dominant_hz=None, amplitude=None, width_hz=None,
                  snr_db=None, entropy=None, stability=None, peaks=[], quality="short",
                  spectrogram=dict(time_ms=[], frequency_hz=[], power=[]),
                  fft=dict(frequency_hz=[], amplitude=[]), lomb_scargle=None,
                  autocorrelation=dict(lag_ms=[], correlation=[]), fragments=len(runs), samples=0)
    run = _select(runs)
    if run is None:
        return result
    t = (run.t - run.t[0]) / 1000
    x, slope = _trend(t, run.x)
    result.update(samples=len(t), block_id=run.block, start_ms=float(run.t[0]), end_ms=float(run.t[-1]),
                  mean=float(run.x.mean()), rms=float(np.sqrt(np.mean(run.x ** 2))),
                  std=float(run.x.std()), peak_to_peak=float(np.ptp(run.x)), slope_per_s=slope)
    if len(t) < _MIN:
        return result
    if np.max(abs(x)) <= 32 * np.finfo(float).eps * np.max(abs(run.x)):
        result["quality"] = "flat"
        return result

    n = 1 + int(np.floor(run.duration / run.dt + 1e-8))
    if n < _MIN:
        return result
    grid = np.linspace(0, t[-1], n)
    y = np.interp(grid, t, x)
    fs = (n - 1) / t[-1]
    step = fs / n
    jitter = float(np.std(np.diff(t)) / np.mean(np.diff(t)))
    result.update(sample_rate_hz=float(fs), resolution_hz=float(step), jitter_cv=jitter)
    ac = signal.correlate(y, y, method="fft")[n - 1:]
    if ac[0] <= 0:
        result["quality"] = "flat"
        return result
    lags = _indices(n // 2 + 1, 128, np.arange(8))
    result["autocorrelation"] = dict(lag_ms=(lags * 1000 / fs).tolist(),
                                     correlation=(ac[lags] / ac[0]).tolist())

    # Среднее квадратов модулей STFT — Welch с тем же окном и detrend=False.
    fw, tw, stft = _windows(y, fs)
    density = abs(stft) ** 2
    density[1:-1 if (n // 4) % 2 == 0 else None] *= 2
    psd = density.mean(axis=1)
    p = psd[1:] / psd[1:].sum()
    result["entropy"] = float(-np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(len(p)))
    prominent = np.unique(np.r_[np.argmax(psd), np.argmax(density, axis=0)])
    keep = _indices(len(fw), 256, prominent)
    result.update(frequency_hz=fw[keep].tolist(), power=psd[keep].tolist())
    keep = _indices(len(fw), 96, prominent)
    result["spectrogram"] = dict(time_ms=(run.t[0] + tw * 1000).tolist(),
                                 frequency_hz=fw[keep].tolist(), power=density[keep].tolist())

    window = signal.windows.hann(n, sym=False)
    freq = np.fft.rfftfreq(n, 1 / fs)
    amp = abs(np.fft.rfft(window * y)) / window.sum()
    amp[1:-1 if n % 2 == 0 else None] *= 2
    peaks = signal.find_peaks(amp)[0]
    peaks = peaks[np.argsort(-amp[peaks])[:8]]
    keep = _indices(len(freq), 256, peaks)
    result["fft"] = dict(frequency_hz=freq[keep].tolist(), amplitude=amp[keep].tolist())
    widths = signal.peak_widths(amp ** 2, peaks)[0] * step
    result["peaks"] = [dict(frequency_hz=float(freq[i]), amplitude=float(amp[i]), width_hz=float(w))
                       for i, w in zip(peaks, widths)]
    main = int(np.argmax(amp[1:]) + 1)
    if jitter > .05:
        result["lomb_scargle"], main = _lomb(t, x, freq, peaks)
    if main < 4 or main == len(freq) - 1:
        result["quality"] = "unresolved"
        return result
    f, amplitude, residual = _fit(t, x, freq[main], step, freq[-1])
    stable = _stability(grid, y, f)
    result["stability"] = stable
    if 0 < residual < 1:
        result["snr_db"] = float(10 * np.log10((1 - residual) / residual))
    if f / step < 4 - 1e-5:
        result["quality"] = "unresolved"
    elif 1 - residual < max(.15, _noise_floor(n)):
        result["quality"] = "noise"
    elif stable < .75:
        result["quality"] = "unstable"
    else:
        result.update(quality="ok", dominant_hz=f, amplitude=amplitude)
        if main in peaks:
            result["width_hz"] = float(widths[np.flatnonzero(peaks == main)[0]])
    return result


def spectrum(times_ms, values) -> dict:
    """Спектр одного канала. None/NaN/Inf разрывают ряд; входы не изменяются."""
    return _spectrum(_runs(times_ms, values))


def _common(first, second):
    """Самое длинное непрерывное пересечение; не обязательно два длиннейших ряда."""
    i = j = 0
    best, duration = None, 0
    while i < len(first) and j < len(second):
        a, b = first[i], second[j]
        start, end = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
        if a.block == b.block and end - start > duration and min(len(a.t), len(b.t)) >= _MIN:
            sections = []
            for run in (a, b):
                lo, hi = np.searchsorted(run.t, start), np.searchsorted(run.t, end, side="right")
                if hi - lo < _MIN or np.ptp(run.x[lo:hi]) == 0:
                    break
                sections.append(_Run(run.t[lo:hi], run.x[lo:hi], run.block))
            if len(sections) == 2:
                best, duration = sections, end - start
        if a.t[-1] <= b.t[-1]:
            i += 1
        else:
            j += 1
    return best


def _aligned(run, grid, dt):
    x, _ = _trend(run.t, run.x)
    if dt > 1.05 * run.dt:
        # Перед снижением частоты срезаем верхние 10% у нового Найквиста
        # фильтром Баттерворта 6-го порядка без фазового сдвига.
        local = np.linspace(run.t[0], run.t[-1], 1 + round(run.duration / run.dt))
        sos = signal.butter(6, .9 * run.dt / dt, output="sos")
        filtered = signal.sosfiltfilt(sos, np.interp(local, run.t, x))
        return np.interp(grid, local, filtered)
    return np.interp(grid, run.t, x)


def _pair(first, second):
    common = _common(first, second)
    if not common:
        return None
    a, b = common
    start, end = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
    n = 1 + int(np.floor((end - start) / max(a.dt, b.dt) + 1e-8))
    if n < _MIN:
        return None
    dt = (end - start) / (n - 1)
    grid = np.linspace(start, end, n)
    x, y = (_aligned(r, grid, dt) for r in common)
    if any(np.max(abs(v)) <= 32 * np.finfo(float).eps * np.max(abs(r.x))
           for v, r in zip((x, y), common)):
        return None
    # Нормировка общей энергией штрафует короткие перекрытия. Ищем по модулю
    # в пределах четверти записи, при равных значениях выбираем ближайший к нулю.
    lags = np.arange(-(n // 4), n // 4 + 1)
    corr = signal.correlate(y, x, method="fft")[n - 1 + lags]
    corr /= np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))
    candidates = np.flatnonzero(np.isclose(abs(corr), np.max(abs(corr))))
    best = candidates[np.argmin(abs(lags[candidates]))]
    f, _, u = _windows(x, 1000 / dt)
    _, _, v = _windows(y, 1000 / dt)
    cross = np.mean(u.conj() * v, axis=1)
    joint = np.mean(abs(u) ** 2, axis=1) * np.mean(abs(v) ** 2, axis=1)
    coherence = np.divide(abs(cross) ** 2, joint, out=np.zeros_like(joint), where=joint > 0)
    peak = 1 + np.argmax(joint[1:])
    keep = _indices(len(f), 128, [peak])
    lag = float(lags[best] * dt) if corr[best] ** 2 >= _noise_floor(n) else None
    return dict(block_id=a.block, start_ms=float(start), end_ms=float(end), samples=n,
                lag_ms=lag, correlation=float(np.clip(corr[best], -1, 1)),
                frequency_hz=f[keep].tolist(), coherence=coherence[keep].clip(0, 1).tolist(),
                phase_rad=np.angle(cross[keep]).tolist(), joint_peak_hz=float(f[peak]),
                joint_phase_rad=float(np.angle(cross[peak])),
                joint_coherence=float(np.clip(coherence[peak], 0, 1)))


def _raw_rows(rows, hand, axis):
    """Снимок обеих осей на общей метке либо отдельный отсчёт axis/value."""
    snapshots = {}
    field = "raw_" + axis
    for row in rows:
        if row.get("hand") != hand:
            continue
        if field not in row and row.get("axis") != axis:
            continue
        key = row.get("block_id"), row.get("segment"), row.get("time_ms")
        snapshots[key] = row if field in row else {**row, field: row.get("value")}
    return list(snapshots.values())


def _channels(trial, motor, notes):
    meta = trial.get("meta", {})
    pauses = sorted({r["time_ms"] for r in trial.get("events", [])
                     if r.get("event") in ("pause", "resume")})
    channels = {}

    def add(rows, fields, role, prefix="", eye=False):
        if not rows:
            return
        t = np.array([r.get("time_ms") for r in rows], dtype=float)
        blocks = np.array([r.get("block_id", 1) for r in rows])
        segments = np.array([r.get("segment") for r in rows], dtype=object)
        cuts = ((blocks[1:] != blocks[:-1]) | (segments[1:] != segments[:-1])
                | (np.diff(np.searchsorted(pauses, t, side="right")) != 0))
        for field in fields:
            values = [r.get(field) if not eye or (r.get("gaze_valid") and not r.get("blink"))
                      else None for r in rows]
            runs = _runs(t, values, cuts, blocks)
            if runs:
                channels[prefix + field] = (role, runs)

    webcam = meta.get("tracker") == "mediapipe"
    gaze = trial.get("gaze", [])
    role = "webcam_technical" if webcam else "tracking"
    add(gaze, ("gaze_x", "gaze_y", "left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y"),
        role, eye=True)
    add(gaze, ("head_x", "head_y", "head_yaw", "head_pitch", "head_roll"), role)
    if webcam and gaze:
        notes.append("Координаты веб-камеры отражают также шум трекинга. Спектр только "
                     "технический, не свидетельство патологии.")
    physics = trial.get("physics", [])
    add(trial.get("display") or physics, ("object_x", "object_y"), "object")
    add(physics, ("disturbance_x", "disturbance_y"), "disturbance")
    add(trial.get("stimulus", []), ("x", "y"), "stimulus", prefix="stimulus_")
    regular = (meta.get("input") != "keyboard"
               and meta.get("equipment", {}).get("raw_regular") is True)
    if regular:
        for hand in ("left", "right"):
            for axis in ("x", "y"):
                add(_raw_rows(trial.get("raw", []), hand, axis), ("raw_" + axis,),
                    "raw", prefix=hand + "_")
    elif trial.get("raw") or trial.get("controls") or meta.get("input") == "keyboard":
        notes.append("Кнопки и события изменения стика не являются непрерывными измерениями. "
                     "Для спектра рук нужен полный поток raw и equipment.raw_regular=true.")
    add((motor or {}).get("series", []), ("left_residual", "right_residual"), "model")
    if any(role == "model" for role, _ in channels.values()):
        notes.append("Остатки — расчётные компоненты управления, не измерение тремора.")
    return channels


def _pair_names():
    yield "left_residual", "right_residual"
    for axis, angle in (("x", "head_yaw"), ("y", "head_pitch")):
        left, right = "left_raw_" + axis, "right_raw_" + axis
        gaze, head = "gaze_" + axis, "head_" + axis
        obj, stimulus, force = "object_" + axis, "stimulus_" + axis, "disturbance_" + axis
        yield left, right
        yield "left_eye_" + axis, "right_eye_" + axis
        yield head, gaze
        yield angle, gaze
        yield stimulus, gaze
        yield stimulus, head
        yield obj, gaze
        yield force, obj
        for hand, residual in ((left, "left_residual"), (right, "right_residual")):
            yield force, hand
            yield stimulus, hand
            yield gaze, hand
            yield head, hand
            yield hand, obj
            yield hand, residual
            yield force, residual
            yield residual, obj
            yield gaze, residual


def _references(trial, signals, notes):
    background = trial.get("meta", {}).get("equipment", {}).get("background", {})
    if trial.get("name") == "equipment":
        notes.append("Проба оборудования: измеренные спектры служат техническим фоном.")
    elif not background:
        notes.append("Эталон технического фона не передан; шум оборудования не исключён.")
    stimuli = {(r.get("block_id", 1), r.get("axis"), r["frequency_hz"])
               for r in trial.get("stimulus", []) if r.get("frequency_hz") is not None}
    for name, spec in signals.items():
        f = spec["dominant_hz"]
        matches = spec["matches"] = []
        spec["independent_hz"] = None
        if f is None:
            continue
        if trial.get("name") == "equipment":
            matches.append("equipment")
            continue
        if spec["role"] in ("stimulus", "disturbance"):
            continue
        resolution = spec["resolution_hz"]
        reference = background.get(name, {})
        if (reference.get("dominant_hz") is not None and
                abs(f - reference["dominant_hz"]) <= max(resolution, reference.get("resolution_hz", 0))):
            matches.append("background")
        axis = name[-1] if name.endswith(("_x", "_y")) else None
        if any(block == spec["block_id"] and (not axis or not a or axis == a)
               and abs(f - hz) <= resolution for block, a, hz in stimuli):
            matches.append("stimulus")
        for key, other in signals.items():
            if (other["role"] in ("stimulus", "disturbance") and other["dominant_hz"] is not None
                    and other["block_id"] == spec["block_id"]
                    and (not axis or key.endswith("_" + axis))
                    and min(spec["end_ms"], other["end_ms"]) > max(spec["start_ms"], other["start_ms"])
                    and abs(f - other["dominant_hz"]) <= max(resolution, other["resolution_hz"])):
                matches.append(key)
        if matches:
            notes.append(f"{name}: частота совпадает с эталоном ({', '.join(matches)}).")
        else:
            spec["independent_hz"] = f


def analyze_spectra(trial, motor) -> dict:
    """Не использует controls как отсчёты. Только raw_regular=True разрешает raw.

    Имена каналов совпадают с полями, кроме stimulus_x/y и left/right_raw_x/y.
    metrics содержит <канал>_<показатель>, <A>_<B>_<показатель> для пар.
    Пары без подходящего общего фрагмента не возвращаются.
    """
    notes = ["Каждый спектр описывает один непрерывный фрагмент. Совпадения частот "
             "со стимулами и техническим фоном не считаются независимыми пиками."]
    channels = _channels(trial, motor, notes)
    signals = {name: dict(_spectrum(runs), role=role) for name, (role, runs) in channels.items()}
    _references(trial, signals, notes)
    metrics = {f"{name}_{key}": spec[key] for name, spec in signals.items()
               for key in ("dominant_hz", "independent_hz", "amplitude", "width_hz",
                           "snr_db", "entropy", "stability", "rms", "std")}
    pairs = {}
    for a, b in _pair_names():
        if a not in channels or b not in channels:
            continue
        pair = _pair(channels[a][1], channels[b][1])
        if pair:
            pairs[f"{a}:{b}"] = pair
            for key in ("lag_ms", "correlation", "joint_coherence", "joint_phase_rad"):
                metrics[f"{a}_{b}_{key}"] = pair[key]
    if any(s["quality"] != "ok" for s in signals.values()):
        notes.append("Доминирующая частота не выдаётся для коротких, постоянных, шумовых, "
                     "неустойчивых рядов и неразрешённых пиков.")
    return dict(metrics=metrics, signals=signals, pairs=pairs, notes=notes, events=[], series=[])
