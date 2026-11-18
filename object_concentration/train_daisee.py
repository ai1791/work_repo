"""Второй источник состояния: DAiSEE рядом с COLET.

COLET по-прежнему отвечает за четыре уровня нагрузки и пишет state.json.
Здесь — отдельные вероятности по роликам лекции: скука, непонимание,
вовлечённость, фрустрация. «Устал» не размечен и в эту модель не входит.

Ролик уже около 10 с. Из кадра YuNet берёт те же 11 глазных признаков:
доля кадра для взгляда, пятно зрачка, открытость. Закрытый глаз — когда пятна нет.
Это не Tobii и не каскад Хаара: в OpenCV 5 каскадов нет.
Положительный класс — метка DAiSEE 2 или 3 (high / very high).
Обучение на Train и Validation, проверка на Test: у этих частей нет общих людей.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from object_concentration.features import (
    FEATURE_NAMES,
    SAMPLE_HZ,
    WINDOW_SECONDS,
    EyeSample,
    baseline_pupil,
    window_features,
)
from object_concentration.state_model import FEATURE_COUNT, default_model_dir, save_affect_model
from object_concentration.track import make_frame_tracker

POSITIVE_AT = 2
LABEL_FIELDS = (
    ("Boredom", "скука"),
    ("Confusion", "не понимает"),
    ("Engagement", "вовлечённость"),
    ("Frustration", "фрустрация"),
)
CLASS_NAMES = tuple(name for _field, name in LABEL_FIELDS)
FRAME_STRIDE = 4
LOGISTIC_STEPS = 600
_CACHE_NAME = "features.npz"

_SPLIT_FILES = {
    "train": "Labels/TrainLabels.csv",
    "validation": "Labels/ValidationLabels.csv",
    "test": "Labels/TestLabels.csv",
}


def missing_archive_message(path: str) -> str:
    return (
        f"Архив DAiSEE не найден: {path}. "
        "Положите туда DAiSEE.zip или распакованный каталог с Labels и DataSet "
        "и запустите снова. Это второй источник, веса COLET он не заменяет."
    )


def subject_of_clip(clip_id: str) -> str:
    """Папка человека в DAiSEE — первые 6 цифр ролика, например 1100011002."""
    stem = Path(clip_id).stem
    if len(stem) < 7 or not stem.isdigit():
        raise ValueError(f"Не похоже на ролик DAiSEE: {clip_id}")
    return stem[:6]


def labels_of_row(row: dict[str, str]) -> np.ndarray:
    values = []
    for field, _name in LABEL_FIELDS:
        text = row.get(field, "").strip()
        if text == "":
            raise ValueError(f"В строке нет метки {field}")
        values.append(int(text))
    return np.asarray(values, dtype=np.int64)


def positive_targets(labels: np.ndarray) -> np.ndarray:
    """1, если уровень DAiSEE не ниже high."""
    return (np.asarray(labels) >= POSITIVE_AT).astype(np.float64)


def features_from_track(samples: list[EyeSample]) -> np.ndarray | None:
    """Один вектор на ролик. Короткий ролик — None."""
    fitted = _fit_span(samples)
    if fitted is None:
        return None
    dense = _dense_window(fitted)
    vector = window_features(dense, baseline_pupil(dense))
    if vector is None or vector.shape != (FEATURE_COUNT,):
        return None
    return vector


def fit_binary(features: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Независимые сигмоиды. target формы (окна, головы), значения 0 или 1."""
    count, _width = features.shape
    heads = target.shape[1]
    weights = np.zeros((heads, features.shape[1]), dtype=np.float64)
    bias = np.zeros(heads, dtype=np.float64)
    sample_weight = np.ones_like(target, dtype=np.float64)
    for head in range(heads):
        positive = target[:, head] >= 0.5
        n_pos = int(positive.sum())
        n_neg = count - n_pos
        if n_pos == 0 or n_neg == 0:
            raise RuntimeError(f"У головы {head} нет обоих классов")
        sample_weight[positive, head] = count / (2.0 * n_pos)
        sample_weight[~positive, head] = count / (2.0 * n_neg)
    learning_rate = 0.3
    for step in range(LOGISTIC_STEPS):
        logits = features @ weights.T + bias
        residual = (_sigmoid(logits) - target) * sample_weight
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
        raise RuntimeError("Логистическая регрессия DAiSEE разошлась")
    return weights, bias


def binary_counts(truth: np.ndarray, scores: np.ndarray) -> tuple[int, int, int, int]:
    predicted = scores >= 0.5
    true = truth >= 0.5
    tp = int(np.sum(predicted & true))
    fp = int(np.sum(predicted & ~true))
    fn = int(np.sum(~predicted & true))
    tn = int(np.sum(~predicted & ~true))
    return tp, fp, fn, tn


class LayoutError(Exception):
    """Каталог или zip есть, но это не DAiSEE."""


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def _fit_span(samples: list[EyeSample]) -> list[EyeSample] | None:
    if len(samples) < 2:
        return None
    origin = samples[0].t
    span = samples[-1].t - origin
    if span + 0.5 < WINDOW_SECONDS:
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


def _blend(left: float | None, right: float | None, mix: float) -> float | None:
    left_ok = left is not None and math.isfinite(left)
    right_ok = right is not None and math.isfinite(right)
    if left_ok and right_ok:
        return (1.0 - mix) * float(left) + mix * float(right)
    if left_ok:
        return float(left)
    if right_ok:
        return float(right)
    return None


def _dense_window(samples: list[EyeSample]) -> list[EyeSample]:
    """Сетка 30 Гц. Редкие кадры ролика растягиваются линейно, иначе окно их не видит."""
    count = int(round(WINDOW_SECONDS * SAMPLE_HZ)) + 1
    grid = np.linspace(samples[0].t, samples[-1].t, count, dtype=np.float64)
    times = np.asarray([sample.t for sample in samples], dtype=np.float64)
    dense: list[EyeSample] = []
    last = len(samples) - 1
    for moment in grid:
        left = int(np.searchsorted(times, float(moment), side="right")) - 1
        left = min(max(left, 0), last)
        right = min(left + 1, last)
        first, second = samples[left], samples[right]
        span = second.t - first.t
        mix = 0.0 if right == left or span <= 1e-9 else (float(moment) - first.t) / span
        mix = min(1.0, max(0.0, mix))
        x_value = _blend(first.x, second.x, mix)
        y_value = _blend(first.y, second.y, mix)
        blink = first.blink if mix < 0.5 else second.blink
        dense.append(
            EyeSample(
                t=float(moment),
                x=x_value,
                y=y_value,
                valid=x_value is not None and y_value is not None and first.valid and second.valid,
                openness=_blend(first.openness, second.openness, mix),
                pupil=_blend(first.pupil, second.pupil, mix),
                blink=blink,
            )
        )
    return dense


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cache_path() -> Path:
    return _project_root() / "data" / "daisee" / _CACHE_NAME


def _resolve_data(given: str | None) -> Path:
    if given:
        return Path(given)
    local = _project_root() / "data" / "daisee"
    if (local / "DAiSEE.zip").is_file() or (local / "Labels" / "TrainLabels.csv").is_file():
        return local
    nested = local / "DAiSEE" / "Labels" / "TrainLabels.csv"
    if nested.is_file():
        return local / "DAiSEE"
    download = Path.home() / "Downloads" / "DAiSEE.zip"
    if download.is_file():
        return download
    return local


def _read_table(text: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for raw in reader:
        rows.append({(key or "").strip(): (value or "").strip() for key, value in raw.items()})
    return rows


def _split_of_path(name: str) -> str | None:
    parts = name.replace("\\", "/").split("/")
    for part in parts:
        folded = part.casefold()
        if folded == "train":
            return "train"
        if folded == "validation":
            return "validation"
        if folded == "test":
            return "test"
    return None


class _ZipSource:
    def __init__(self, path: Path):
        self.path = path
        self._zip = zipfile.ZipFile(path)

    def close(self) -> None:
        self._zip.close()

    def table(self, relative: str) -> list[dict[str, str]]:
        member = self._member(relative)
        text = self._zip.read(member).decode("utf-8-sig", "replace")
        return _read_table(text)

    def videos(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for name in self._zip.namelist():
            self._keep_video(found, name)
        return found

    def materialize(self, internal: str, dest: Path) -> None:
        with self._zip.open(internal) as source, dest.open("wb") as target:
            shutil.copyfileobj(source, target)

    def _member(self, relative: str) -> str:
        suffix = relative.replace("\\", "/")
        matches = [name for name in self._zip.namelist() if name.replace("\\", "/").endswith(suffix)]
        if not matches:
            raise LayoutError(f"В архиве нет {relative}")
        return matches[0]

    def _keep_video(self, found: dict[str, str], name: str) -> None:
        lowered = name.lower()
        if "/genderclips/" in lowered.replace("\\", "/"):
            return
        if not (lowered.endswith(".avi") or lowered.endswith(".mp4")):
            return
        if _split_of_path(name) is None:
            return
        stem = Path(name).stem
        previous = found.get(stem)
        if previous is None or (previous.lower().endswith(".mp4") and lowered.endswith(".avi")):
            found[stem] = name


class _DirSource:
    def __init__(self, root: Path):
        self.root = root

    def close(self) -> None:
        return None

    def table(self, relative: str) -> list[dict[str, str]]:
        matches = list(self.root.rglob(Path(relative).name))
        if not matches:
            raise LayoutError(f"В каталоге нет {relative}")
        return _read_table(matches[0].read_text(encoding="utf-8-sig"))

    def videos(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for path in self.root.rglob("*"):
            if path.is_file():
                _ZipSource._keep_video(self, found, str(path))
        return found

    def materialize(self, internal: str, dest: Path) -> None:
        shutil.copyfile(internal, dest)


def _open_source(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        return _ZipSource(path)
    if path.is_dir():
        return _DirSource(path)
    raise LayoutError(f"Ожидался zip или каталог DAiSEE, получено: {path}")


def _load_cache(path: Path) -> dict[str, tuple[str, str, np.ndarray, np.ndarray]]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as blob:
        clips = blob["clip"].astype(str)
        subjects = blob["subject"].astype(str)
        splits = blob["split"].astype(str)
        labels = np.asarray(blob["labels"], dtype=np.int64)
        features = np.asarray(blob["features"], dtype=np.float64)
    loaded = {}
    for index, clip in enumerate(clips):
        loaded[str(clip)] = (str(subjects[index]), str(splits[index]), labels[index], features[index])
    return loaded


def _save_cache(path: Path, rows: dict[str, tuple[str, str, np.ndarray, np.ndarray]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    order = sorted(rows)
    temporary = path.with_name("features-writing.npz")
    np.savez_compressed(
        str(temporary),
        clip=np.asarray(order),
        subject=np.asarray([rows[clip][0] for clip in order]),
        split=np.asarray([rows[clip][1] for clip in order]),
        labels=np.stack([rows[clip][2] for clip in order]).astype(np.int64),
        features=np.stack([rows[clip][3] for clip in order]).astype(np.float64),
    )
    temporary.replace(path)


def _clip_samples(video_path: Path, cv2, detect) -> list[EyeSample]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return []
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps < 5.0 or fps > 120.0:
        fps = 30.0
    samples: list[EyeSample] = []
    frame_index = 0
    try:
        while True:
            if frame_index % FRAME_STRIDE == 0:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                sample = detect(frame)
                samples.append(
                    EyeSample(
                        t=frame_index / fps,
                        x=sample.point[0] if sample.point else None,
                        y=sample.point[1] if sample.point else None,
                        valid=sample.point is not None,
                        openness=sample.openness,
                        pupil=sample.pupil,
                        blink=sample.blink,
                    )
                )
            elif not capture.grab():
                break
            frame_index += 1
    finally:
        capture.release()
    return samples


def _extract_missing(source, videos: dict[str, str], pending: list[tuple[str, str, str, np.ndarray]], cache, limit: int | None) -> None:
    from object_concentration.track import import_cv2

    cv2 = import_cv2()
    try:
        detect = make_frame_tracker(cv2)
    except RuntimeError as exc:
        raise LayoutError(str(exc)) from exc
    work = _cache_path().parent
    work.mkdir(parents=True, exist_ok=True)
    temporary = work / "_clip.avi"
    done = 0
    started = __import__("time").perf_counter()
    chosen = pending if limit is None else pending[:limit]
    for clip, subject, split, labels in chosen:
        internal = videos[clip]
        suffix = Path(internal).suffix or ".avi"
        temporary = temporary.with_suffix(suffix)
        vector = None
        try:
            source.materialize(internal, temporary)
            samples = _clip_samples(temporary, cv2, detect)
            vector = features_from_track(samples)
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
            print(f"Пропуск {clip}: {exc}", flush=True)
        finally:
            if temporary.exists():
                temporary.unlink()
        done += 1
        if vector is not None:
            cache[clip] = (subject, split, labels, np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0))
        if done % 20 == 0 or done == len(chosen):
            _save_cache(_cache_path(), cache)
            elapsed = __import__("time").perf_counter() - started
            rate = elapsed / done
            print(
                f"Роликов {done}/{len(chosen)}, с вектором {len(cache)}, "
                f"{rate:.2f} с на ролик",
                flush=True,
            )


def _scores(features: np.ndarray, mean: np.ndarray, std: np.ndarray, weights, bias) -> np.ndarray:
    filled = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    standardized = (filled - mean) / std
    standardized = np.clip(standardized, -8.0, 8.0)
    return _sigmoid(standardized @ weights.T + bias)


def _fit_and_save(cache: dict[str, tuple[str, str, np.ndarray, np.ndarray]]) -> Path:
    train_rows = [row for row in cache.values() if row[1] in {"train", "validation"}]
    test_rows = [row for row in cache.values() if row[1] == "test"]
    if len({row[0] for row in train_rows}) < 2 or len({row[0] for row in test_rows}) < 2:
        raise LayoutError("Мало людей в обучении или в тесте DAiSEE")
    train_x = np.stack([row[3] for row in train_rows])
    train_y = positive_targets(np.stack([row[2] for row in train_rows]))
    test_x = np.stack([row[3] for row in test_rows])
    test_y = positive_targets(np.stack([row[2] for row in test_rows]))
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    weights, bias = fit_binary((train_x - mean) / std, train_y)
    scores = _scores(test_x, mean, std, weights, bias)
    print(
        f"Обучение: роликов {len(train_rows)}, людей {len({row[0] for row in train_rows})}. "
        f"Тест: роликов {len(test_rows)}, людей {len({row[0] for row in test_rows})}.",
        flush=True,
    )
    for index, name in enumerate(CLASS_NAMES):
        tp, fp, fn, tn = binary_counts(test_y[:, index], scores[:, index])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        base = float(test_y[:, index].mean())
        print(
            f"{name}: база {base:.3f}, точность {precision:.3f}, полнота {recall:.3f}, "
            f"F1 {f1:.3f}, tp {tp}, fp {fp}, fn {fn}, tn {tn}",
            flush=True,
        )
    path = save_affect_model(
        default_model_dir(),
        feature_names=list(FEATURE_NAMES),
        classes=list(CLASS_NAMES),
        mean=mean,
        std=std,
        coef=weights,
        intercept=bias,
        positive_at=POSITIVE_AT,
    )
    print(f"Веса DAiSEE: {path}", flush=True)
    return path


def _labeled_videos(source, videos: dict[str, str]) -> list[tuple[str, str, str, np.ndarray]]:
    rows: list[tuple[str, str, str, np.ndarray]] = []
    seen: set[str] = set()
    for split, relative in _SPLIT_FILES.items():
        for row in source.table(relative):
            clip = Path(row.get("ClipID", "")).stem
            if not clip or clip in seen or clip not in videos:
                continue
            seen.add(clip)
            parts = videos[clip].replace("\\", "/").split("/")
            subject = parts[-3] if len(parts) >= 3 and parts[-3].isdigit() else subject_of_clip(clip)
            rows.append((clip, subject, split, labels_of_row(row)))
    if not rows:
        raise LayoutError("В DAiSEE нет размеченных роликов")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Обучить второй источник состояния по DAiSEE")
    parser.add_argument("--data", default=None, help="DAiSEE.zip или распакованный каталог")
    parser.add_argument("--limit", type=int, default=None, help="Снять признаки только с N новых роликов и не сохранять веса")
    args = parser.parse_args(argv)
    path = _resolve_data(args.data)
    try:
        source = _open_source(path)
    except FileNotFoundError:
        print(missing_archive_message(str(path)), file=sys.stderr)
        return 1
    except LayoutError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        videos = source.videos()
        catalog = _labeled_videos(source, videos)
        cache = _load_cache(_cache_path())
        pending = [row for row in catalog if row[0] not in cache]
        print(
            f"DAiSEE: размеченных роликов {len(catalog)}, уже с вектором {len(cache)}, осталось {len(pending)}",
            flush=True,
        )
        if pending and args.limit != 0:
            _extract_missing(source, videos, pending, cache, args.limit)
        if args.limit is not None:
            print("Лимит задан, daisee.json не перезаписывался.", flush=True)
            return 0
        _fit_and_save(cache)
    except LayoutError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
