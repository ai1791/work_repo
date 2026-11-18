"""Предиктор состояния по одному вектору признаков.

Веса лежат в object_concentration/models/state.json. Базовый классификатор —
мультиномиальная логистическая регрессия на numpy: measure не импортирует torch.
torch подключается только внутри загрузки kind=tcn. Нет файла, битый json
или tcn без torch/state.pt — load_predictor возвращает None и не бросает исключение.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SAMPLE_HZ = 30
WINDOW_SECONDS = 10
TCN_SEQUENCE_LENGTH = 8
TCN_CHANNELS = 32
TCN_KERNEL = 3
TCN_DILATIONS = (1, 2, 4)
TCN_DROPOUT = 0.2
FEATURE_COUNT = 11

_NAN_FILL = 0.0


def default_model_dir() -> Path:
    return Path(__file__).resolve().parent / "models"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    total = np.sum(exponent, axis=-1, keepdims=True)
    return exponent / total


def build_tcn(torch_module, n_features: int, n_classes: int):
    """Каузальная TCN: 3 блока, 32 канала, ядро 3, расширения 1, 2, 4.

    Память только назад: свёртка дополняется слева, правый хвост отрезается.
    На вход — (batch, time, features). Наружу — логиты последнего шага.
    torch_module передаётся снаружи, чтобы импорт torch не был на уровне модуля.
    """

    nn = torch_module.nn

    class CausalConv1d(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, kernel: int, dilation: int):
            super().__init__()
            self.pad = (kernel - 1) * dilation
            self.conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel,
                dilation=dilation,
                padding=self.pad,
            )

        def forward(self, x):
            y = self.conv(x)
            if self.pad:
                y = y[:, :, : -self.pad]
            return y

    class TCNBlock(nn.Module):
        def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
            super().__init__()
            self.conv1 = CausalConv1d(channels, channels, kernel, dilation)
            self.conv2 = CausalConv1d(channels, channels, kernel, dilation)
            self.drop = nn.Dropout(dropout)
            self.act = nn.ReLU()

        def forward(self, x):
            residual = x
            y = self.drop(self.act(self.conv1(x)))
            y = self.drop(self.act(self.conv2(y)))
            return self.act(y + residual)

    class StateTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Conv1d(n_features, TCN_CHANNELS, 1)
            self.blocks = nn.ModuleList(
                [
                    TCNBlock(TCN_CHANNELS, TCN_KERNEL, dilation, TCN_DROPOUT)
                    for dilation in TCN_DILATIONS
                ]
            )
            self.head = nn.Linear(TCN_CHANNELS, n_classes)

        def forward(self, x):
            y = x.transpose(1, 2)
            y = self.input(y)
            for block in self.blocks:
                y = block(y)
            return self.head(y[:, :, -1])

    return StateTCN()


class Predictor:
    """Классификатор одного окна. classes — подписи в порядке логитов."""

    classes: tuple[str, ...]

    def __init__(self, payload: dict, network=None, torch_module=None):
        self.classes = tuple(payload["classes"])
        self.kind = payload["kind"]
        self._mean = np.asarray(payload["mean"], dtype=np.float64)
        self._std = np.asarray(payload["std"], dtype=np.float64)
        self._std = np.where(np.abs(self._std) < 1e-12, 1.0, self._std)
        self._nan_fill = float(payload.get("nan_fill", _NAN_FILL))
        default_length = TCN_SEQUENCE_LENGTH if payload["kind"] == "tcn" else 1
        self._sequence_length = max(1, int(payload.get("sequence_length", default_length)))
        if self.kind == "baseline":
            self._coef = np.asarray(payload["coef"], dtype=np.float64)
            self._intercept = np.asarray(payload["intercept"], dtype=np.float64)
        else:
            self._coef = None
            self._intercept = None
        self._network = network
        self._torch = torch_module

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        """features формы (11,). nan заменяется на 0, затем (x - mean) / std.

        Для tcn вектор ставится на последний шаг, слева — нули после нормировки.
        Возвращает подпись класса и вероятность этого класса.
        """

        values = np.asarray(features, dtype=np.float64)
        if values.size != self._mean.shape[0]:
            raise ValueError(
                f"Ожидался вектор признаков длины {self._mean.shape[0]}, получено {values.shape}"
            )
        values = values.reshape(-1)
        values = np.nan_to_num(
            values,
            nan=self._nan_fill,
            posinf=self._nan_fill,
            neginf=self._nan_fill,
        )
        standardized = (values - self._mean) / self._std
        logits = self._logits(standardized)
        probabilities = _softmax(logits)
        index = int(np.argmax(probabilities))
        return self.classes[index], float(probabilities[index])

    def _logits(self, standardized: np.ndarray) -> np.ndarray:
        if self._network is None:
            return standardized @ self._coef.T + self._intercept
        length = self._sequence_length
        sequence = np.zeros((length, standardized.shape[0]), dtype=np.float64)
        sequence[-1] = standardized
        torch_module = self._torch
        with torch_module.no_grad():
            tensor = torch_module.tensor(sequence, dtype=torch_module.float32).unsqueeze(0)
            logits = self._network(tensor).detach().cpu().numpy().reshape(-1)
        return logits


def load_predictor(model_dir: str | Path | None = None) -> Predictor | None:
    """По умолчанию object_concentration/models рядом с пакетом.

    None, если state.json нет, файл битый, или для tcn нет torch/state.pt.
    Не бросает исключение из-за отсутствия весов.
    """

    try:
        directory = default_model_dir() if model_dir is None else Path(model_dir)
        path = directory / "state.json"
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not _payload_ok(payload):
            return None
        if payload["kind"] == "baseline":
            return Predictor(payload)
        return _load_tcn_predictor(directory, payload)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None


def _payload_ok(payload: dict) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("kind") not in {"baseline", "tcn"}:
        return False
    names = payload.get("feature_names")
    mean = payload.get("mean")
    std = payload.get("std")
    classes = payload.get("classes")
    if not isinstance(names, list) or len(names) != FEATURE_COUNT:
        return False
    if not isinstance(mean, list) or len(mean) != FEATURE_COUNT:
        return False
    if not isinstance(std, list) or len(std) != FEATURE_COUNT:
        return False
    if not _finite_numbers(mean) or not _finite_numbers(std):
        return False
    if not isinstance(classes, list) or not classes:
        return False
    if any(not isinstance(name, str) or not name for name in classes):
        return False
    if payload["kind"] != "baseline":
        return True
    coef = payload.get("coef")
    intercept = payload.get("intercept")
    if not isinstance(coef, list) or len(coef) != len(classes):
        return False
    for row in coef:
        if not isinstance(row, list) or len(row) != FEATURE_COUNT or not _finite_numbers(row):
            return False
    if not isinstance(intercept, list) or len(intercept) != len(classes):
        return False
    return _finite_numbers(intercept)


def _finite_numbers(values) -> bool:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(array).all())


def _load_tcn_predictor(directory: Path, payload: dict) -> Predictor | None:
    weights = directory / "state.pt"
    if not weights.is_file():
        return None
    try:
        import torch
    except ImportError:
        return None
    try:
        blob = _torch_load(torch, weights)
        state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
        model = build_tcn(torch, FEATURE_COUNT, len(payload["classes"]))
        model.load_state_dict(state)
        model.eval()
        return Predictor(payload, network=model, torch_module=torch)
    except Exception:
        return None


def _torch_load(torch_module, path: Path):
    try:
        return torch_module.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch_module.load(path, map_location="cpu")


def _as_vector(values: np.ndarray) -> list[float]:
    return [float(item) for item in np.asarray(values, dtype=np.float64).reshape(-1)]


def save_runtime_model(
    directory: str | Path,
    *,
    kind: str,
    feature_names: list[str],
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray | None = None,
    intercept: np.ndarray | None = None,
    state_dict=None,
    torch_module=None,
    sequence_length: int = TCN_SEQUENCE_LENGTH,
) -> Path:
    """Пишет state.json и, для tcn, state.pt. Каталог создаётся только здесь."""

    if kind not in {"baseline", "tcn"}:
        raise ValueError(f"Неизвестный вид модели: {kind}")
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError("В модели должно быть 11 признаков")
    mean_array = np.nan_to_num(np.asarray(mean, dtype=np.float64), nan=_NAN_FILL)
    std_array = np.asarray(std, dtype=np.float64).copy()
    std_array = np.where(np.abs(std_array) < 1e-12, 1.0, std_array)
    if not np.isfinite(mean_array).all() or not np.isfinite(std_array).all():
        raise ValueError("mean/std модели не конечны")

    payload: dict = {
        "kind": kind,
        "feature_names": [str(name) for name in feature_names],
        "sample_hz": SAMPLE_HZ,
        "window_seconds": WINDOW_SECONDS,
        "classes": [str(name) for name in classes],
        "mean": _as_vector(mean_array),
        "std": _as_vector(std_array),
        "nan_fill": _NAN_FILL,
    }
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    weights = target / "state.pt"
    if kind == "tcn":
        if torch_module is None or state_dict is None:
            raise ValueError("Для TCN нужны веса state.pt")
        payload["sequence_length"] = int(sequence_length)
        blob = {
            "state_dict": state_dict,
            "n_features": FEATURE_COUNT,
            "n_classes": len(classes),
            "sequence_length": int(sequence_length),
        }
        temporary = weights.with_suffix(".pt.tmp")
        try:
            torch_module.save(blob, temporary)
            temporary.replace(weights)
        finally:
            if temporary.exists():
                temporary.unlink()
    else:
        if coef is None or intercept is None:
            raise ValueError("Для базового классификатора нужны coef и intercept")
        coef_array = np.asarray(coef, dtype=np.float64)
        intercept_array = np.asarray(intercept, dtype=np.float64)
        if coef_array.shape != (len(classes), FEATURE_COUNT):
            raise ValueError("coef должен иметь форму (классы, 11)")
        if intercept_array.shape != (len(classes),):
            raise ValueError("intercept должен иметь длину числа классов")
        if not np.isfinite(coef_array).all() or not np.isfinite(intercept_array).all():
            raise ValueError("Веса логистической регрессии не конечны")
        payload["coef"] = [_as_vector(row) for row in coef_array]
        payload["intercept"] = _as_vector(intercept_array)
        if weights.is_file():
            weights.unlink()

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    json_path = target / "state.json"
    temporary_json = json_path.with_suffix(".json.tmp")
    try:
        temporary_json.write_text(text, encoding="utf-8")
        temporary_json.replace(json_path)
    finally:
        if temporary_json.exists():
            temporary_json.unlink()
    return json_path


AFFECT_FILE = "daisee.json"
# Стандартизованный признак дальше этого модуля не двигает логит.
# Взгляд COLET и DAiSEE в долях кадра, а съёмка кладёт в CSV пиксели.
_AFFECT_CLIP = 8.0


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class AffectPredictor:
    """Независимые логистические головы. Несколько состояний могут быть одновременно."""

    classes: tuple[str, ...]

    def __init__(self, payload: dict):
        self.classes = tuple(payload["classes"])
        self._mean = np.asarray(payload["mean"], dtype=np.float64)
        self._std = np.asarray(payload["std"], dtype=np.float64)
        self._std = np.where(np.abs(self._std) < 1e-12, 1.0, self._std)
        self._nan_fill = float(payload.get("nan_fill", _NAN_FILL))
        self._coef = np.asarray(payload["coef"], dtype=np.float64)
        self._intercept = np.asarray(payload["intercept"], dtype=np.float64)

    def predict(self, features: np.ndarray) -> list[tuple[str, float]]:
        """Вероятность каждого состояния по одному вектору (11,). Порядок — classes."""
        values = np.asarray(features, dtype=np.float64).reshape(-1)
        if values.size != self._mean.shape[0]:
            raise ValueError(
                f"Ожидался вектор признаков длины {self._mean.shape[0]}, получено {values.shape}"
            )
        values = np.nan_to_num(
            values,
            nan=self._nan_fill,
            posinf=self._nan_fill,
            neginf=self._nan_fill,
        )
        standardized = (values - self._mean) / self._std
        standardized = np.clip(standardized, -_AFFECT_CLIP, _AFFECT_CLIP)
        probabilities = _sigmoid(standardized @ self._coef.T + self._intercept)
        return [
            (name, float(probabilities[index]))
            for index, name in enumerate(self.classes)
        ]


def load_affect(model_dir: str | Path | None = None) -> AffectPredictor | None:
    """Второй источник, DAiSEE. None, если daisee.json нет или он битый.

    Не читает state.json и не подменяет классификатор нагрузки COLET.
    """
    try:
        directory = default_model_dir() if model_dir is None else Path(model_dir)
        path = directory / AFFECT_FILE
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not _affect_ok(payload):
            return None
        return AffectPredictor(payload)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None


def _affect_ok(payload: dict) -> bool:
    if not isinstance(payload, dict) or payload.get("kind") != "binary":
        return False
    names = payload.get("feature_names")
    classes = payload.get("classes")
    mean = payload.get("mean")
    std = payload.get("std")
    coef = payload.get("coef")
    intercept = payload.get("intercept")
    if not isinstance(names, list) or len(names) != FEATURE_COUNT:
        return False
    if not isinstance(classes, list) or not classes:
        return False
    if any(not isinstance(name, str) or not name for name in classes):
        return False
    if not isinstance(mean, list) or len(mean) != FEATURE_COUNT or not _finite_numbers(mean):
        return False
    if not isinstance(std, list) or len(std) != FEATURE_COUNT or not _finite_numbers(std):
        return False
    if not isinstance(coef, list) or len(coef) != len(classes):
        return False
    for row in coef:
        if not isinstance(row, list) or len(row) != FEATURE_COUNT or not _finite_numbers(row):
            return False
    if not isinstance(intercept, list) or len(intercept) != len(classes):
        return False
    return _finite_numbers(intercept)


def save_affect_model(
    directory: str | Path,
    *,
    feature_names: list[str],
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
    positive_at: int,
) -> Path:
    """Пишет daisee.json. state.json COLET не трогает."""
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError("В модели должно быть 11 признаков")
    if not classes:
        raise ValueError("Нужна хотя бы одна голова")
    mean_array = np.nan_to_num(np.asarray(mean, dtype=np.float64), nan=_NAN_FILL)
    std_array = np.asarray(std, dtype=np.float64).copy()
    std_array = np.where(np.abs(std_array) < 1e-12, 1.0, std_array)
    coef_array = np.asarray(coef, dtype=np.float64)
    intercept_array = np.asarray(intercept, dtype=np.float64)
    if coef_array.shape != (len(classes), FEATURE_COUNT):
        raise ValueError("coef должен иметь форму (классы, 11)")
    if intercept_array.shape != (len(classes),):
        raise ValueError("intercept должен иметь длину числа классов")
    if (
        not np.isfinite(mean_array).all()
        or not np.isfinite(std_array).all()
        or not np.isfinite(coef_array).all()
        or not np.isfinite(intercept_array).all()
    ):
        raise ValueError("Веса второй модели не конечны")
    payload = {
        "kind": "binary",
        "source": "DAiSEE",
        "positive_at": int(positive_at),
        "feature_names": [str(name) for name in feature_names],
        "sample_hz": SAMPLE_HZ,
        "window_seconds": WINDOW_SECONDS,
        "classes": [str(name) for name in classes],
        "mean": _as_vector(mean_array),
        "std": _as_vector(std_array),
        "nan_fill": _NAN_FILL,
        "coef": [_as_vector(row) for row in coef_array],
        "intercept": _as_vector(intercept_array),
    }
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / AFFECT_FILE
    temporary_json = json_path.with_suffix(".json.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        temporary_json.write_text(text, encoding="utf-8")
        temporary_json.replace(json_path)
    finally:
        if temporary_json.exists():
            temporary_json.unlink()
    return json_path
