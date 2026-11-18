"""Текст состояния взгляда для measure и для живой съёмки.

Оба пути зовут assess. Без файла весов предиктор не строится, концентрацию это не меняет.
"""

from __future__ import annotations

from object_concentration.features import (
    EyeSample,
    baseline_pupil,
    fatigue_flag,
    window_features,
)
from object_concentration.state_model import load_affect, load_predictor

_cached_predictor = None
_predictor_loaded = False
_cached_affect = None
_affect_loaded = False


def _predictor():
    """Один раз на процесс: живой кадр не должен заново читать json."""
    global _cached_predictor, _predictor_loaded
    if not _predictor_loaded:
        _cached_predictor = load_predictor()
        _predictor_loaded = True
    return _cached_predictor


def _affect():
    """DAiSEE рядом с COLET. Свой файл, свой кэш."""
    global _cached_affect, _affect_loaded
    if not _affect_loaded:
        _cached_affect = load_affect()
        _affect_loaded = True
    return _cached_affect


def assess(samples: list[EyeSample]) -> dict:
    """Единая оценка для measure и capture.

    ready — есть вектор окна 10 с. weights — предиктор нагрузки COLET загрузился.
    affect_weights — головы DAiSEE. Усталость считается правилом и без весов.
    Нет окна — ready False, predict не зовётся.
    """
    baseline = baseline_pupil(samples)
    vector = window_features(samples, baseline)
    predictor = _predictor()
    affect_model = _affect()
    label = None
    probability = None
    affect = None
    if vector is not None and predictor is not None:
        label, probability = predictor.predict(vector)
        probability = float(probability)
    if vector is not None and affect_model is not None:
        affect = affect_model.predict(vector)
    return {
        "ready": vector is not None,
        "label": label,
        "probability": probability,
        "fatigue": fatigue_flag(samples),
        "weights": predictor is not None,
        "affect": affect,
        "affect_weights": affect_model is not None,
    }


def _lecture_line(result: dict, heading: str) -> str:
    """Вторая строка: DAiSEE, не классы нагрузки COLET."""
    if not result.get("affect_weights"):
        return f"{heading}: недоступно, нет весов"
    if not result["ready"] or not result.get("affect"):
        return f"{heading}: ещё мало данных"
    parts = ", ".join(f"{name} {probability:.2f}" for name, probability in result["affect"])
    return f"{heading}: {parts}"


def format_state_report(result: dict, windows: int) -> str:
    """Блок measure. Каждая строка заканчивается переводом строки.

    Нет весов важнее короткой записи: файл весов не появится от длины ролика.
    """
    if not result["weights"]:
        state = "Состояние: недоступно, нет весов"
    elif not result["ready"]:
        state = "Состояние: ещё мало данных"
    else:
        state = (
            f"Состояние: {result['label']} ({result['probability']:.2f}), окон: {windows}"
        )
    fatigue = result["fatigue"]
    if fatigue is True:
        tired = "Усталость: да (правило по морганию и открытости глаза, не выход сети)"
    elif fatigue is False:
        tired = "Усталость: нет (правило по морганию и открытости глаза, не выход сети)"
    else:
        tired = "Усталость: нет данных по морганию или открытости глаза"
    return f"{state}\n{_lecture_line(result, heading='По лекции')}\n{tired}\n"


def format_state_line(result: dict) -> str:
    """Одна строка съёмки. Короткое окно важнее отсутствия весов: первые секунды ещё не окно."""
    if not result["ready"]:
        text = "состояние: ещё мало данных"
    elif not result["weights"]:
        text = "состояние: недоступно, нет весов"
    else:
        text = f"состояние: {result['label']} {result['probability']:.2f}"
    if result["ready"] and result.get("affect_weights") and result.get("affect"):
        text += ", " + _lecture_line(result, heading="по лекции")
    fatigue = result["fatigue"]
    if fatigue is True:
        text += ", усталость: да"
    elif fatigue is False:
        text += ", усталость: нет"
    return text
