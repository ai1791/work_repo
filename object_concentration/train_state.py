"""Обучение состояния по открытому датасету COLET.

Каталог по умолчанию: data/colet, внутри data_v3.mat из COLET_v3.zip.
Источник: https://zenodo.org/records/7766785 , лицензия CC BY 4.0.
Статья: Ktistakis et al., Computer Methods and Programs in Biomedicine, 2022,
DOI 10.1016/j.cmpb.2022.106989.

Четыре задания — четыре уровня нагрузки, и она растёт от первого к четвёртому:
одна задача без спешки, одна задача в цейтноте, несколько задач, несколько задач
в цейтноте. «Устал» сюда не входит: это по-прежнему правило по морганию.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from object_concentration.features import FEATURE_NAMES, EyeSample, baseline_pupil, window_features
from object_concentration.state_model import (
    FEATURE_COUNT,
    TCN_SEQUENCE_LENGTH,
    build_tcn,
    default_model_dir,
    save_runtime_model,
)

WINDOW_SECONDS = 10.0
STEP_SECONDS = 1.0
CV_FOLDS = 5
LOGISTIC_STEPS = 600
TCN_EPOCHS = 25
TCN_BATCH = 128
# Pupil Core считает взгляд надёжным, когда confidence не ниже этого порога.
GAZE_CONFIDENCE = 0.6
PUPIL_CONFIDENCE = 0.6

# Индекс задания в data_v3.mat — номер из readme (1..4), не порядок показа.
# В статье CWTask1 < CWTask2 < CWTask3 < CWTask4.
CLASS_ORDER = (
    "низкая нагрузка",
    "цейтнот",
    "несколько задач",
    "высокая нагрузка",
)


class LayoutError(Exception):
    """Каталог есть, но это не запись COLET, которую можно обучить."""


@dataclass
class Example:
    subject: str
    segment: str
    t_start: float
    features: np.ndarray
    class_name: str
    class_index: int = -1
    history: list[np.ndarray] | None = None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def missing_archive_message(path: str) -> str:
    return (
        f"Архив датасета не найден: {path}. "
        "Положите туда COLET (data_v3.mat из COLET_v3.zip, "
        "https://zenodo.org/records/7766785) и запустите снова."
    )


def _find_mat(root: Path) -> Path | None:
    if root.is_file() and root.suffix.lower() == ".mat":
        return root
    if not root.is_dir():
        return None
    direct = root / "data_v3.mat"
    if direct.is_file():
        return direct
    found = sorted(root.rglob("data_v3.mat"))
    if found:
        return found[0]
    any_mat = sorted(root.rglob("*.mat"))
    return any_mat[0] if len(any_mat) == 1 else None


def _is_frame(value) -> bool:
    return hasattr(value, "columns") and hasattr(value, "to_numpy")


def _unwrap(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    return value


def _items(value) -> list:
    value = _unwrap(value)
    if value is None:
        return []
    if _is_frame(value) or isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [_unwrap(item) for item in value]
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [_unwrap(item) for item in value.reshape(-1)]
    return [value]


def _field(container, name: str):
    if isinstance(container, dict):
        for key, value in container.items():
            if str(key).casefold() == name:
                return value
        return None
    return getattr(container, name, None)


def _column(frame, *names: str) -> np.ndarray | None:
    if not _is_frame(frame):
        return None
    lookup = {str(column).casefold(): column for column in frame.columns}
    for name in names:
        found = lookup.get(name.casefold())
        if found is None:
            continue
        series = frame[found]
        values = series.to_numpy()
        if getattr(values, "dtype", None) == object:
            values = np.array(
                [np.nan if item is None or item == "" else item for item in values.reshape(-1)],
                dtype=object,
            )
        try:
            numeric = np.asarray(values, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        return numeric
    return None


def _pupil_at(gaze_t: np.ndarray, pupil) -> np.ndarray:
    missing = np.full(gaze_t.shape, np.nan, dtype=np.float64)
    if not _is_frame(pupil) or len(pupil) == 0:
        return missing
    times = _column(pupil, "pupil_timestamp", "timestamp")
    diameter = _column(pupil, "diameter", "diameter_3d")
    if times is None or diameter is None or len(times) != len(diameter):
        return missing
    confidence = _column(pupil, "confidence")
    if confidence is None or len(confidence) != len(times):
        confidence = np.ones(len(times), dtype=np.float64)
    good = np.isfinite(times) & np.isfinite(diameter) & (diameter > 0) & (confidence >= PUPIL_CONFIDENCE)
    times = times[good]
    diameter = diameter[good]
    if times.size == 0:
        return missing
    order = np.argsort(times)
    times = times[order]
    diameter = diameter[order]
    keys = np.round(times, 5)
    unique, inverse = np.unique(keys, return_inverse=True)
    sums = np.zeros(unique.shape, dtype=np.float64)
    counts = np.zeros(unique.shape, dtype=np.float64)
    np.add.at(sums, inverse, diameter)
    np.add.at(counts, inverse, 1.0)
    means = sums / np.maximum(counts, 1.0)
    filled = np.interp(gaze_t, unique, means)
    outside = (gaze_t < unique[0]) | (gaze_t > unique[-1])
    filled[outside] = np.nan
    return filled


def _blink_mask(gaze_t: np.ndarray, blinks) -> np.ndarray | None:
    """True/False на каждый отсчёт. None — таблицы морганий нет, флаг неизвестен."""
    if blinks is None:
        return None
    if not _is_frame(blinks) or len(blinks) == 0:
        return np.zeros(gaze_t.shape, dtype=bool)
    starts = _column(blinks, "start_timestamp", "start")
    if starts is None:
        return None
    ends = _column(blinks, "end_timestamp", "end")
    if ends is None:
        duration = _column(blinks, "duration")
        if duration is None or len(duration) != len(starts):
            return None
        scale = 0.001 if np.nanmedian(duration) > 5.0 else 1.0
        ends = starts + duration * scale
    mask = np.zeros(gaze_t.shape, dtype=bool)
    for start, end in zip(starts, ends):
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            continue
        mask |= (gaze_t >= start) & (gaze_t <= end)
    return mask


def _samples_for_task(gaze, pupil, blinks) -> list[EyeSample]:
    if not _is_frame(gaze) or len(gaze) < 2:
        return []
    times = _column(gaze, "gaze_timestamp", "timestamp")
    x_values = _column(gaze, "norm_pos_x", "x")
    y_values = _column(gaze, "norm_pos_y", "y")
    if times is None or x_values is None or y_values is None:
        return []
    if not (len(times) == len(x_values) == len(y_values)):
        return []
    confidence = _column(gaze, "confidence")
    if confidence is None or len(confidence) != len(times):
        confidence = np.ones(len(times), dtype=np.float64)
    order = np.argsort(times)
    times = times[order]
    x_values = x_values[order]
    y_values = y_values[order]
    confidence = confidence[order]
    finite_t = times[np.isfinite(times)]
    if finite_t.size < 2:
        return []
    origin = float(finite_t[0])
    relative = times - origin
    pupils = _pupil_at(times, pupil)
    blinks_at = _blink_mask(times, blinks)
    samples: list[EyeSample] = []
    for index, stamp in enumerate(relative):
        if not math.isfinite(stamp):
            continue
        x_value = float(x_values[index])
        y_value = float(y_values[index])
        point_ok = math.isfinite(x_value) and math.isfinite(y_value)
        valid = point_ok and float(confidence[index]) >= GAZE_CONFIDENCE
        pupil_value = float(pupils[index])
        pupil_out = pupil_value if math.isfinite(pupil_value) else None
        blink = None if blinks_at is None else bool(blinks_at[index])
        samples.append(
            EyeSample(
                t=float(stamp),
                x=x_value if point_ok else None,
                y=y_value if point_ok else None,
                valid=valid,
                openness=None,
                pupil=pupil_out,
                blink=blink,
            )
        )
    return samples


def _windows(samples: list[EyeSample], baseline: float | None, subject: str, task_index: int, class_name: str):
    if len(samples) < 2:
        return [], 0
    made: list[Example] = []
    empty = 0
    segment = f"{subject}-task{task_index + 1}"
    last = samples[-1].t
    start = samples[0].t
    left = 0
    count = len(samples)
    while start + WINDOW_SECONDS <= last + 1e-4:
        end = start + WINDOW_SECONDS
        while left < count and samples[left].t < start - 1e-6:
            left += 1
        right = left
        while right < count and samples[right].t <= end + 1e-4:
            right += 1
        chunk = _span_to_window(samples[left:right])
        vector = None if chunk is None else window_features(chunk, baseline)
        if vector is None:
            empty += 1
        else:
            values = np.asarray(vector, dtype=np.float64).reshape(-1)
            if values.shape != (FEATURE_COUNT,):
                raise LayoutError(
                    f"window_features вернул форму {values.shape}, ожидалась ({FEATURE_COUNT},)"
                )
            made.append(
                Example(
                    subject=subject,
                    segment=segment,
                    t_start=start,
                    features=np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0),
                    class_name=class_name,
                )
            )
        start += STEP_SECONDS
    return made, empty


def _span_to_window(samples: list[EyeSample]) -> list[EyeSample] | None:
    """Подгоняет срез к ровно 10 с. Крайние отсчёты не попадают в границы окна на шаг 240 Гц."""
    if len(samples) < 2:
        return None
    origin = samples[0].t
    span = samples[-1].t - origin
    if span + 0.05 < WINDOW_SECONDS:
        return None
    if abs(span - WINDOW_SECONDS) <= 1e-6:
        return samples
    scale = WINDOW_SECONDS / span
    return [
        EyeSample(
            t=(sample.t - origin) * scale,
            x=sample.x,
            y=sample.y,
            valid=sample.valid,
            openness=sample.openness,
            pupil=sample.pupil,
            blink=sample.blink,
        )
        for sample in samples
    ]


def _load_workspace(path: Path):
    try:
        from mat73_reader import load
    except ImportError as exc:
        raise LayoutError(
            "Для data_v3.mat нужен пакет mat73-reader: py -3 -m pip install -r requirements-state.txt"
        ) from exc
    try:
        workspace = load(str(path))
    except Exception as exc:
        raise LayoutError(f"Не удалось прочитать {path.name}: {exc}") from exc
    data = workspace.get("Data") if isinstance(workspace, dict) else None
    if not isinstance(data, dict) or "task" not in data:
        keys = ", ".join(workspace.keys()) if isinstance(workspace, dict) else type(workspace).__name__
        raise LayoutError(f"В {path.name} нет Data.task. На верхнем уровне: {keys}")
    return data


def load_examples(root: Path) -> tuple[list[Example], int]:
    mat = _find_mat(root)
    if mat is None:
        raise LayoutError(
            f"В {root} нет data_v3.mat. Ожидается распакованный COLET_v3.zip "
            "(https://zenodo.org/records/7766785)."
        )
    print(f"Файл: {mat}")
    data = _load_workspace(mat)
    subjects = _items(data["task"])
    if len(subjects) < 2:
        raise LayoutError(f"В Data.task испытуемых: {len(subjects)}. Нужны хотя бы двое.")
    print(f"Испытуемых в файле: {len(subjects)}", flush=True)
    examples: list[Example] = []
    empty = 0
    used_subjects = 0
    for index, subject in enumerate(subjects):
        subject_id = f"{index + 1:02d}"
        gaze_tasks = _items(_field(subject, "gaze"))
        pupil_tasks = _items(_field(subject, "pupil"))
        blink_tasks = _items(_field(subject, "blinks"))
        if len(gaze_tasks) < 4:
            print(f"Испытуемый {subject_id}: заданий взгляда {len(gaze_tasks)}, пропущен")
            continue
        kept = 0
        for task_index, class_name in enumerate(CLASS_ORDER):
            pupil = pupil_tasks[task_index] if task_index < len(pupil_tasks) else None
            blinks = blink_tasks[task_index] if task_index < len(blink_tasks) else None
            gaze = gaze_tasks[task_index]
            samples = _samples_for_task(gaze, pupil, blinks)
            span = 0.0 if len(samples) < 2 else samples[-1].t - samples[0].t
            if len(samples) < 2 or span < WINDOW_SECONDS:
                empty += 1
                continue
            baseline = baseline_pupil(samples)
            made, missed = _windows(samples, baseline, subject_id, task_index, class_name)
            examples.extend(made)
            empty += missed
            kept += len(made)
        if kept:
            used_subjects += 1
            print(f"Испытуемый {subject_id}: окон {kept}", flush=True)
    if used_subjects < 2 or not examples:
        raise LayoutError(
            "Из COLET не собралось окон на двух испытуемых. "
            "Нужны столбцы gaze_timestamp, norm_pos_x, norm_pos_y и четыре задания."
        )
    print(f"Испытуемых с окнами: {used_subjects}")
    return examples, empty


def classes_present(examples: list[Example]) -> list[str]:
    names = {example.class_name for example in examples}
    return [name for name in CLASS_ORDER if name in names]


def attach_histories(examples: list[Example]) -> None:
    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(example.segment, []).append(example)
    for group in groups.values():
        group.sort(key=lambda item: item.t_start)
        running: list[np.ndarray] = []
        previous = None
        for example in group:
            if previous is not None and abs((example.t_start - previous) - STEP_SECONDS) > 0.35:
                running = []
            running.append(example.features)
            example.history = [row.copy() for row in running[-TCN_SEQUENCE_LENGTH:]]
            previous = example.t_start


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=-1, keepdims=True)


def fit_logistic(features: np.ndarray, target: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    count, _width = features.shape
    weights = np.zeros((n_classes, features.shape[1]), dtype=np.float64)
    bias = np.zeros(n_classes, dtype=np.float64)
    one_hot = np.eye(n_classes, dtype=np.float64)[target]
    class_count = np.bincount(target, minlength=n_classes).astype(np.float64)
    class_weight = np.zeros(n_classes, dtype=np.float64)
    present = class_count > 0
    class_weight[present] = class_count[present].sum() / class_count[present]
    class_weight[present] /= class_weight[present].mean()
    sample_weight = class_weight[target]
    learning_rate = 0.3
    for step in range(LOGISTIC_STEPS):
        logits = features @ weights.T + bias
        residual = (_softmax(logits) - one_hot) * sample_weight[:, None]
        grad_w = residual.T @ features / count + 1e-4 * weights
        grad_b = residual.sum(axis=0) / count
        if step in {200, 400}:
            learning_rate *= 0.5
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
        grad_norm = float(np.linalg.norm(grad_w) + np.linalg.norm(grad_b))
        if not math.isfinite(grad_norm) or grad_norm < 1e-6:
            break
    if not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise RuntimeError("Логистическая регрессия разошлась")
    return weights, bias


def fit_norm(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return mean, std


def apply_norm(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (features - mean) / std


def sequences_of(examples: list[Example], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    out = np.zeros((len(examples), TCN_SEQUENCE_LENGTH, FEATURE_COUNT), dtype=np.float64)
    for index, example in enumerate(examples):
        history = np.stack(example.history, axis=0)
        out[index, -len(history) :] = (history - mean) / std
    return out


def fold_assignments(subjects: list[str], counts: dict[str, int], n_splits: int) -> list[set[str]]:
    order = sorted(subjects, key=lambda subject: (-counts[subject], subject))
    buckets: list[set[str]] = [set() for _ in range(n_splits)]
    sizes = [0] * n_splits
    for subject in order:
        index = min(range(n_splits), key=lambda item: (sizes[item], item))
        buckets[index].add(subject)
        sizes[index] += counts[subject]
    covered: set[str] = set()
    for bucket in buckets:
        if covered & bucket:
            raise RuntimeError("Испытуемый попал в два фолда")
        covered |= bucket
    if covered != set(subjects):
        raise RuntimeError("Не все испытуемые попали в фолды")
    return buckets


def _scores(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, predicted in zip(y_true, y_pred):
        matrix[int(truth), int(predicted)] += 1
    recalls = []
    f1_values = []
    used = []
    for class_index in range(n_classes):
        true_positive = float(matrix[class_index, class_index])
        support = int(matrix[class_index].sum())
        predicted = int(matrix[:, class_index].sum())
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        recalls.append(recall)
        f1_values.append(f1)
        used.append(support > 0)
    if any(used):
        macro = float(np.mean([value for value, flag in zip(f1_values, used) if flag]))
    else:
        macro = 0.0
    return matrix, recalls, macro


def _stack(examples: list[Example]) -> np.ndarray:
    return np.stack([example.features for example in examples], axis=0)


def _targets(examples: list[Example]) -> np.ndarray:
    return np.asarray([example.class_index for example in examples], dtype=np.int64)


def _try_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _train_tcn(torch_module, sequences: np.ndarray, target: np.ndarray, n_classes: int):
    torch_module.manual_seed(0)
    model = build_tcn(torch_module, FEATURE_COUNT, n_classes)
    model.train()
    counts = np.bincount(target, minlength=n_classes).astype(np.float64)
    present = counts > 0
    class_weight = np.zeros(n_classes, dtype=np.float64)
    class_weight[present] = counts[present].sum() / counts[present]
    class_weight[present] /= class_weight[present].mean()
    loss_fn = torch_module.nn.CrossEntropyLoss(
        weight=torch_module.tensor(class_weight, dtype=torch_module.float32)
    )
    optimizer = torch_module.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    inputs = torch_module.tensor(sequences, dtype=torch_module.float32)
    labels = torch_module.tensor(target, dtype=torch_module.long)
    generator = torch_module.Generator()
    generator.manual_seed(0)
    count = inputs.shape[0]
    for _epoch in range(TCN_EPOCHS):
        permutation = torch_module.randperm(count, generator=generator)
        for start in range(0, count, TCN_BATCH):
            batch = permutation[start : start + TCN_BATCH]
            optimizer.zero_grad()
            logits = model(inputs[batch])
            loss = loss_fn(logits, labels[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def _predict_tcn(torch_module, model, sequences: np.ndarray) -> np.ndarray:
    model.eval()
    chunks = []
    with torch_module.no_grad():
        for start in range(0, len(sequences), 512):
            batch = torch_module.tensor(sequences[start : start + 512], dtype=torch_module.float32)
            chunks.append(model(batch).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def cross_validate(examples: list[Example], class_names: list[str], torch_module):
    subjects = sorted({example.subject for example in examples})
    counts: dict[str, int] = {}
    for example in examples:
        counts[example.subject] = counts.get(example.subject, 0) + 1
    n_splits = min(CV_FOLDS, len(subjects))
    buckets = fold_assignments(subjects, counts, n_splits)
    n_classes = len(class_names)
    baseline_fold = []
    tcn_fold = []
    baseline_true = []
    baseline_pred = []
    tcn_true = []
    tcn_pred = []
    for fold_index, test_subjects in enumerate(buckets):
        train = [example for example in examples if example.subject not in test_subjects]
        test = [example for example in examples if example.subject in test_subjects]
        if {example.subject for example in train} & {example.subject for example in test}:
            raise RuntimeError("Окна одного испытуемого попали и в обучение, и в тест")
        mean, std = fit_norm(_stack(train))
        weights, bias = fit_logistic(apply_norm(_stack(train), mean, std), _targets(train), n_classes)
        train_norm = apply_norm(_stack(train), mean, std)
        test_norm = apply_norm(_stack(test), mean, std)
        train_truth = _targets(train)
        baseline_labels = np.argmax(test_norm @ weights.T + bias, axis=1)
        baseline_train = np.argmax(train_norm @ weights.T + bias, axis=1)
        truth = _targets(test)
        _matrix, _recalls, macro = _scores(truth, baseline_labels, n_classes)
        baseline_fold.append(macro)
        baseline_true.append(truth)
        baseline_pred.append(baseline_labels)
        base_train_acc = float(np.mean(baseline_train == train_truth))
        base_test_acc = float(np.mean(baseline_labels == truth))
        line = (
            f"Фолд {fold_index + 1}/{n_splits}: baseline "
            f"обучение {base_train_acc:.3f}, тест {base_test_acc:.3f}, macro-F1 {macro:.3f}"
        )
        if torch_module is not None:
            print(
                f"Фолд {fold_index + 1}/{n_splits}: обучение TCN, эпох {TCN_EPOCHS}",
                flush=True,
            )
            train_seq = sequences_of(train, mean, std)
            model = _train_tcn(torch_module, train_seq, train_truth, n_classes)
            tcn_labels = np.argmax(_predict_tcn(torch_module, model, sequences_of(test, mean, std)), axis=1)
            tcn_train = np.argmax(_predict_tcn(torch_module, model, train_seq), axis=1)
            _matrix, _recalls, tcn_macro = _scores(truth, tcn_labels, n_classes)
            tcn_fold.append(tcn_macro)
            tcn_true.append(truth)
            tcn_pred.append(tcn_labels)
            tcn_train_acc = float(np.mean(tcn_train == train_truth))
            tcn_test_acc = float(np.mean(tcn_labels == truth))
            line += (
                f"; TCN обучение {tcn_train_acc:.3f}, тест {tcn_test_acc:.3f}, "
                f"macro-F1 {tcn_macro:.3f}"
            )
        print(line, flush=True)
    return {
        "n_splits": n_splits,
        "baseline_mean": float(np.mean(baseline_fold)),
        "tcn_mean": None if not tcn_fold else float(np.mean(tcn_fold)),
        "baseline_true": np.concatenate(baseline_true),
        "baseline_pred": np.concatenate(baseline_pred),
        "tcn_true": None if not tcn_true else np.concatenate(tcn_true),
        "tcn_pred": None if not tcn_pred else np.concatenate(tcn_pred),
    }


def _format_confusion(class_names: list[str], matrix: np.ndarray) -> str:
    width = max([8, *(len(name) for name in class_names)])
    header = " " * width + "".join(f"{name:>{width}}" for name in class_names)
    lines = [header]
    for name, row in zip(class_names, matrix):
        cells = "".join(f"{int(value):>{width}d}" for value in row)
        lines.append(f"{name:<{width}}{cells}")
    return "\n".join(lines)


def _print_model_report(title: str, class_names: list[str], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    matrix, recalls, macro = _scores(y_true, y_pred, len(class_names))
    print(f"{title}: macro-F1 по всем тестовым окнам {macro:.3f}")
    print("Матрица ошибок (строка — истинный класс, столбец — предсказанный):")
    print(_format_confusion(class_names, matrix))
    print("Полнота:")
    for name, recall, row in zip(class_names, recalls, matrix):
        print(f"  {name}: {recall:.3f} (окон {int(row.sum())})")


def _assign_classes(examples: list[Example]) -> list[str]:
    class_names = classes_present(examples)
    index = {name: position for position, name in enumerate(class_names)}
    for example in examples:
        example.class_index = index[example.class_name]
    return class_names


def train_from_examples(examples: list[Example], feature_names: list[str]) -> str:
    class_names = _assign_classes(examples)
    attach_histories(examples)
    if len(class_names) < 2:
        only = ", ".join(class_names) if class_names else "нет"
        raise LayoutError(f"Нужны хотя бы два класса, в архиве: {only}.")
    subjects = {example.subject for example in examples}
    if len(subjects) < 2:
        raise LayoutError(f"Нужны хотя бы два испытуемых. Сейчас: {len(subjects)}.")
    torch_module = _try_torch()
    if torch_module is None:
        print("torch не установлен, TCN пропущена. Базовый классификатор будет обучен.")
    else:
        print(
            "TCN: 3 блока, 32 канала, ядро 3, расширения 1, 2, 4, dropout 0.2, "
            f"последовательность {TCN_SEQUENCE_LENGTH}, эпох {TCN_EPOCHS}, "
            "Adam lr 0.001, weight decay 0.0001."
        )
    print(f"Фолдов: {min(CV_FOLDS, len(subjects))} (GroupKFold по испытуемому)")
    report = cross_validate(examples, class_names, torch_module)
    _print_model_report("Базовый классификатор", class_names, report["baseline_true"], report["baseline_pred"])
    if report["tcn_mean"] is not None:
        _print_model_report("TCN", class_names, report["tcn_true"], report["tcn_pred"])
        print(
            f"Средний macro-F1 по фолдам: baseline {report['baseline_mean']:.3f}, "
            f"TCN {report['tcn_mean']:.3f}"
        )
    else:
        print(f"Средний macro-F1 по фолдам: baseline {report['baseline_mean']:.3f}")
    use_tcn = (
        torch_module is not None
        and report["tcn_mean"] is not None
        and report["tcn_mean"] > report["baseline_mean"]
    )
    mean, std = fit_norm(_stack(examples))
    weights, bias = fit_logistic(apply_norm(_stack(examples), mean, std), _targets(examples), len(class_names))
    directory = default_model_dir()
    if use_tcn:
        print("В рантайм сохранена TCN: её средний macro-F1 строго выше базового.")
        model = _train_tcn(torch_module, sequences_of(examples, mean, std), _targets(examples), len(class_names))
        saved = save_runtime_model(
            directory,
            kind="tcn",
            feature_names=feature_names,
            classes=class_names,
            mean=mean,
            std=std,
            state_dict=model.state_dict(),
            torch_module=torch_module,
            sequence_length=TCN_SEQUENCE_LENGTH,
        )
    else:
        if torch_module is None:
            print("В рантайм оставлен базовый классификатор.")
        else:
            print("В рантайм оставлен базовый классификатор: средний macro-F1 TCN не выше базового.")
        saved = save_runtime_model(
            directory,
            kind="baseline",
            feature_names=feature_names,
            classes=class_names,
            mean=mean,
            std=std,
            coef=weights,
            intercept=bias,
        )
    chosen_true = report["tcn_true"] if use_tcn else report["baseline_true"]
    chosen_pred = report["tcn_pred"] if use_tcn else report["baseline_pred"]
    prediction_path = _project_root() / "data" / "colet" / "test_predictions.npz"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        prediction_path,
        y_true=np.asarray(chosen_true, dtype=np.int64),
        y_pred=np.asarray(chosen_pred, dtype=np.int64),
        kind=np.asarray("tcn" if use_tcn else "baseline"),
    )
    test_accuracy = float(np.mean(np.asarray(chosen_true) == np.asarray(chosen_pred)))
    print(
        f"Доля верных на тесте ({'TCN' if use_tcn else 'baseline'}, каждое окно один раз): "
        f"{test_accuracy:.3f}"
    )
    print(f"Предсказания теста: {prediction_path}")
    print("Перед классификатором nan заменён на 0, это записано в модель (nan_fill).")
    print(f"Оценки — GroupKFold по испытуемому. В файл записана модель на всех окнах.")
    print(f"Файл: {saved}")
    return str(saved)


def _print_summary(examples: list[Example], empty: int) -> None:
    print("Классы COLET, нагрузка растёт от первого задания к четвёртому:")
    for name in CLASS_ORDER:
        count = sum(1 for example in examples if example.class_name == name)
        print(f"  {name}: {count}")
    print(f"Испытуемых: {len({example.subject for example in examples})}")
    print(f"Окон: {len(examples)}")
    if empty:
        print(f"Окон без вектора признаков: {empty}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Обучение классификатора нагрузки по открытому датасету COLET."
    )
    parser.add_argument(
        "--data",
        default="data/colet",
        help="Каталог с data_v3.mat или сам файл (по умолчанию data/colet).",
    )
    args = parser.parse_args(argv)
    data = Path(args.data)
    if not data.exists():
        print(missing_archive_message(args.data), file=sys.stderr)
        return 1
    if len(FEATURE_NAMES) != FEATURE_COUNT:
        print(f"FEATURE_NAMES должен содержать 11 признаков, сейчас {len(FEATURE_NAMES)}.", file=sys.stderr)
        return 1
    try:
        examples, empty = load_examples(data)
        _print_summary(examples, empty)
        train_from_examples(examples, [str(name) for name in FEATURE_NAMES])
    except LayoutError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
