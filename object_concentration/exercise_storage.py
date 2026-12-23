"""Независимые журналы упражнения и общая шкала времени."""

import csv
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


_COMMON = ("time_ms", "block_id", "feedback_enabled")
_FIELDS = {
    "physics": (
        "object_x", "object_y", "target_x", "target_y", "velocity_x", "velocity_y",
        "disturbance_x", "disturbance_y", "distance_to_target", "object_inside",
        "highlight_active", "disturbance_id", "left_x", "left_y", "right_x", "right_y",
    ),
    "controls": (
        "hand", "x", "y", "input_event", "input_received_time_ms", "input_applied_time_ms",
        "input_latency_ms", "opposes", "toward_target",
    ),
    "gaze": (
        "segment", "capture_ns", "processed_ns", "processed_ms", "gaze_x", "gaze_y",
        "gaze_valid", "blink", "openness", "pupil", "quality", "filtered_x", "filtered_y",
        "gaze_speed_px_s", "gaze_speed_deg_s", "fast_shift", "fixation_id", "fixation_duration_ms",
        "on_object", "on_target", "gaze_distance_object", "gaze_distance_target", "transition_ms",
    ),
    "events": ("event", "detail"),
}
_RESEARCH = {
    "gaze": ("frame_ok", "wall_ns", "left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y",
             "head_x", "head_y", "head_roll", "head_yaw", "head_pitch"),
    "observation": (
        "segment", "wall_ns", "capture_ns", "processed_ns", "gaze_x", "gaze_y", "gaze_valid", "blink",
        "object_x", "object_y", "target_x", "target_y", "left_x", "left_y", "right_x", "right_y",
        "left_pressed", "right_pressed", "left_raw_x", "left_raw_y", "right_raw_x", "right_raw_y",
    ),
    "raw": ("segment", "hand", "axis", "value", "raw_x", "raw_y", "device_ms"),
    "stimulus": ("segment", "kind", "index", "x", "y", "axis", "path", "frequency_hz",
                 "amplitude_x", "amplitude_y", "hand", "dx", "dy", "shape", "radius", "color"),
    "events": ("segment",),
    "controls": ("segment",),
}
_TEXT = {"hand", "input_event", "event", "detail", "axis", "kind", "path", "shape", "color"}
_INTEGERS = {"block_id", "segment", "capture_ns", "processed_ns", "wall_ns",
             "disturbance_id", "fixation_id", "index"}
_FLAGS = {
    "feedback_enabled", "object_inside", "highlight_active", "opposes", "toward_target",
    "gaze_valid", "blink", "fast_shift", "on_object", "on_target", "frame_ok",
    "left_pressed", "right_pressed",
}
_TIMELINE = (
    *_COMMON, "source", "left_active", "right_active", "left_activation_time_ms",
    "right_activation_time_ms", "concentration_score", *_FIELDS["physics"],
    *_FIELDS["controls"], *_FIELDS["gaze"], *_FIELDS["events"],
)


def _sync(file) -> None:
    file.flush()
    os.fsync(file.fileno())


@contextmanager
def _atomic_file(path: Path, encoding: str = "utf-8"):
    # Временный файл на том же томе; на Windows перед заменой его нужно закрыть.
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding=encoding, newline="", delete=False)
    try:
        with tmp:
            yield tmp
            _sync(tmp)
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def session_lock(path):
    """И запись, и пересборка используют одну системную блокировку, включая восстановление."""
    try:
        from filelock import FileLock, Timeout
    except ImportError as exc:
        raise RuntimeError("Установите зависимости из requirements-exercise.txt") from exc
    try:
        return FileLock(path / ".session.lock").acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("Сессия занята записью или построением отчёта") from exc


class Recorder:
    """Запись одной новой сессии. Уже существующая папка не открывается."""

    def __init__(self, path: Path, metadata: dict):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(metadata)
        self._files = ExitStack()
        self._writers = {}
        self._guard = ExitStack()
        self._guard.enter_context(session_lock(self.path))
        try:
            self._write_metadata(self.metadata.get("status", "recording"))
            streams = dict(_FIELDS)
            if metadata.get("research_trial"):
                for name, extra in _RESEARCH.items():
                    streams[name] = streams.get(name, ()) + extra
            if metadata.get("record_display"):
                streams["display"] = ("object_x", "object_y", "highlight_active")
            for stream, fields in streams.items():
                # Построчный сброс: даже у редких событий не ждём следующего пакета.
                file = self._files.enter_context(
                    (self.path / f"{stream}.csv").open("x", encoding="utf-8-sig", newline="", buffering=1)
                )
                # При закрытии синхронизируем журналы до публикации финального статуса.
                self._files.callback(_sync, file)
                writer = csv.DictWriter(file, _COMMON + fields)
                writer.writeheader()
                self._writers[stream] = writer
        except BaseException:
            with self._guard:
                self._files.close()
            raise

    def _write_metadata(self, status: str) -> None:
        with _atomic_file(self.path / "metadata.json") as file:
            json.dump({**self.metadata, "status": status}, file, ensure_ascii=False, indent=2, allow_nan=False)

    def add(self, stream: str, row: dict) -> None:
        if not self._writers:
            raise RuntimeError("Запись сессии уже завершена")
        if stream not in self._writers:
            raise ValueError(f"Неизвестный поток: {stream}")
        self._writers[stream].writerow(row)

    def close(self, status: str) -> None:
        if self._writers:
            self._writers.clear()
            with self._guard:
                self._files.close()
                self._write_metadata(status)


def _value(name: str, text: str):
    if text == "":
        return None
    if name in _TEXT:
        return text
    if name in _FLAGS:
        if text.lower() in ("true", "1"):
            return True
        if text.lower() in ("false", "0"):
            return False
        raise ValueError(f"Некорректное значение {name}: {text}")
    if name in _INTEGERS:
        return int(text)
    return float(text)


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        # Прерывание возможно и во время создания заголовков.
        return []
    rows = []
    with path.open("rb") as file:
        # Проверяем перевод строки до декодирования: оборваться может даже байт UTF-8.
        lines = (line.decode("utf-8") for line in file if line.endswith(b"\n"))
        reader = csv.reader(lines, strict=True)
        header = next(reader, [])
        if not header:
            return []
        header[0] = header[0].removeprefix("\ufeff")
        try:
            for cells in reader:
                if len(cells) != len(header):
                    raise ValueError(f"Неверное число полей в {path.name}, строка {reader.line_num}")
                rows.append({key: _value(key, text) for key, text in zip(header, cells)})
        except csv.Error as error:
            # Последнее поле detail могло содержать несколько строк в кавычках.
            if str(error) != "unexpected end of data":
                raise
    return rows


def load_session(path: Path) -> tuple[dict, list, list, list, list]:
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8-sig"))
    return (metadata, *(_load_rows(path / f"{stream}.csv") for stream in _FIELDS))


def observation_row(gaze, *, object_xy=(None, None), target_xy=(None, None),
                    hands=None, raw=None) -> dict:
    """Одна строка взгляда с положением объекта и текущим состоянием рук."""
    hands = hands or {}
    raw = raw or {}
    left = hands.get("left", (0.0, 0.0))
    right = hands.get("right", (0.0, 0.0))
    return dict(
        wall_ns=gaze.get("wall_ns"), capture_ns=gaze.get("capture_ns"),
        processed_ns=gaze.get("processed_ns"), segment=gaze.get("segment"),
        gaze_x=gaze.get("gaze_x"), gaze_y=gaze.get("gaze_y"),
        gaze_valid=gaze.get("gaze_valid"), blink=gaze.get("blink"),
        object_x=object_xy[0], object_y=object_xy[1],
        target_x=target_xy[0], target_y=target_xy[1],
        left_x=left[0], left_y=left[1], right_x=right[0], right_y=right[1],
        left_pressed=bool(left[0] or left[1]), right_pressed=bool(right[0] or right[1]),
        left_raw_x=raw.get("left_raw_x"), left_raw_y=raw.get("left_raw_y"),
        right_raw_x=raw.get("right_raw_x"), right_raw_y=raw.get("right_raw_y"),
    )


def load_display(path: Path) -> list[dict]:
    """Фактически показанные состояния; у демо и прежних сессий журнала нет."""
    return _load_rows(path / "display.csv")


def build_timeline(physics, controls, gaze, events, scores) -> list[dict]:
    """Стабильное слияние без округления времени, интерполяции и удаления дублей."""
    streams = (("physics", physics), ("controls", controls), ("gaze", gaze),
               ("events", events), ("scores", scores))
    samples = [(source, row) for source, rows in streams for row in rows]
    samples.sort(key=lambda item: (item[1]["time_ms"], item[1]["block_id"]))
    # Оценка действует и на другие строки в тот же момент, включая кадр физики.
    by_time = {(s["block_id"], s["time_ms"]): s["concentration_score"] for s in scores}
    timeline = []
    block = None
    for source, row in samples:
        if row["block_id"] != block:
            block = row["block_id"]
            snapshot = {}
            vectors = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
            activated = {"left": None, "right": None}
            controlled = set()
            score = None

        now = row["time_ms"]
        score = by_time.get((block, now), score)
        if source == "physics":
            snapshot = {key: row[key] for key in _FIELDS["physics"] if key in row}
            # До первого события руки её состояние известно только из физики.
            for hand in vectors.keys() - controlled:
                vector = (row.get(f"{hand}_x"), row.get(f"{hand}_y"))
                if None not in vector:
                    if any(vector) and not any(vectors[hand]):
                        activated[hand] = now
                    vectors[hand] = vector
        elif source == "controls":
            hand = row["hand"]
            vector = (row["x"], row["y"])
            if any(vector) and (row["input_event"] == "press" or not any(vectors[hand])):
                activated[hand] = now
            controlled.add(hand)
            vectors[hand] = vector

        merged = {**snapshot, "source": source, "concentration_score": score}
        for hand, vector in vectors.items():
            merged[f"{hand}_x"], merged[f"{hand}_y"] = vector
            merged[f"{hand}_active"] = any(vector)
            # После отпускания остаётся время последнего нажатия, даже между кадрами.
            merged[f"{hand}_activation_time_ms"] = activated[hand]
        # Исходные данные приоритетны. Взгляд и события не переносятся в соседние строки.
        merged.update(row)
        timeline.append(merged)
    return timeline


def save_results(path: Path, timeline: list[dict], metrics: dict) -> None:
    """Публикует результаты анализа атомарно для каждого файла, не меняя журналы."""
    path = Path(path)
    # Заголовок есть и у пустой шкалы. Дополнительные показатели могут появиться позднее.
    columns = dict.fromkeys(_TIMELINE)
    for row in timeline:
        columns.update(row)
    with _atomic_file(path / "timeline.csv", "utf-8-sig") as table, \
            _atomic_file(path / "metrics.json") as summary:
        writer = csv.DictWriter(table, list(columns))
        writer.writeheader()
        writer.writerows(timeline)
        json.dump(metrics, summary, ensure_ascii=False, indent=2, allow_nan=False)
