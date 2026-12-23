"""Источники взгляда: зрачок с веб-камеры, радужка MediaPipe, аппаратный Tobii.

В Python нет встроенного айтрекера. По веб-камере зрачок ищется внутри глаз,
которые отмечает детектор лица: каскады Хаара в OpenCV 4 или YuNet в OpenCV 5.
Точку на кадре из такого положения даёт калибровка. MediaPipe и Tobii
подключаются теми же тремя методами open / read / close, если пакеты стоят.
"""

from __future__ import annotations

import math
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from object_concentration.features import LOW_OPEN

# Радужка и контур глаза в Face Landmarker / Face Mesh с refine_landmarks
_IRIS_LEFT = 468
_IRIS_RIGHT = 473
_LEFT_IRIS_RING = (469, 470, 471, 472)
_RIGHT_IRIS_RING = (474, 475, 476, 477)
_LEFT_CORNERS = (33, 133)
_LEFT_LIDS = (159, 145)
_RIGHT_CORNERS = (362, 263)
_RIGHT_LIDS = (386, 374)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


@dataclass(frozen=True)
class TrackSample:
    """Один съём: точка взгляда и то, что источник знает про веко и зрачок."""

    point: tuple[float, float] | None
    openness: float | None
    pupil: float | None
    blink: bool | None


_NO_TRACK = TrackSample(None, None, None, None)


@dataclass(frozen=True)
class GazeMap:
    """Аффинное отображение показания трекера в пиксель кадра: x = a·tx + b·ty + c."""

    x_coef: tuple[float, float, float]
    y_coef: tuple[float, float, float]
    width: int
    height: int

    def apply(self, tracker_x: float, tracker_y: float) -> tuple[int, int] | None:
        if not math.isfinite(tracker_x) or not math.isfinite(tracker_y):
            return None
        x_value = self.x_coef[0] * tracker_x + self.x_coef[1] * tracker_y + self.x_coef[2]
        y_value = self.y_coef[0] * tracker_x + self.y_coef[1] * tracker_y + self.y_coef[2]
        if not math.isfinite(x_value) or not math.isfinite(y_value):
            return None
        x_pixel = min(max(int(round(x_value)), 0), self.width - 1)
        y_pixel = min(max(int(round(y_value)), 0), self.height - 1)
        return x_pixel, y_pixel


def identity_map(width: int, height: int) -> GazeMap:
    """Доля экрана 0..1 → пиксель. Имеет смысл для Tobii на весь монитор."""
    if width <= 0 or height <= 0:
        raise ValueError("Размер кадра должен быть положительным")
    return GazeMap(
        x_coef=(float(width - 1), 0.0, 0.0),
        y_coef=(0.0, float(height - 1), 0.0),
        width=width,
        height=height,
    )


def fit_gaze_map(
    samples: list[tuple[float, float, float, float]],
    width: int,
    height: int,
) -> GazeMap:
    """samples: (tracker_x, tracker_y, pixel_x, pixel_y) с калибровки."""
    if width <= 0 or height <= 0:
        raise ValueError("Размер кадра должен быть положительным")
    if len(samples) < 3:
        raise ValueError("Для калибровки нужны минимум 3 точки")
    if any(not math.isfinite(value) for sample in samples for value in sample):
        raise ValueError("В калибровке есть пустые показания трекера")
    tracker_x = [item[0] for item in samples]
    tracker_y = [item[1] for item in samples]
    if max(tracker_x) - min(tracker_x) < 0.015 or max(tracker_y) - min(tracker_y) < 0.015:
        raise ValueError(
            "Взгляд на точках калибровки почти не различается. "
            "Проверьте свет и что лицо в кадре, и смотрите на каждую точку."
        )
    design = np.asarray([[tx, ty, 1.0] for tx, ty, _sx, _sy in samples], dtype=np.float64)
    screen_x = np.asarray([item[2] for item in samples], dtype=np.float64)
    screen_y = np.asarray([item[3] for item in samples], dtype=np.float64)
    coef_x, _residual_x, rank, _singular = np.linalg.lstsq(design, screen_x, rcond=None)
    coef_y, _residual_y, _rank_y, _singular_y = np.linalg.lstsq(design, screen_y, rcond=None)
    if rank < 3:
        raise ValueError("Точки калибровки лежат слишком близко, взгляд не отобразить на кадр")
    predicted_x = design @ coef_x
    predicted_y = design @ coef_y
    limit = 0.15 * max(width, height)
    if np.max(np.abs(predicted_x - screen_x)) > limit or np.max(np.abs(predicted_y - screen_y)) > limit:
        raise ValueError(
            "Калибровка не сошлась. Смотрите точно на точку и не двигайте голову между точками."
        )
    return GazeMap(
        x_coef=(float(coef_x[0]), float(coef_x[1]), float(coef_x[2])),
        y_coef=(float(coef_y[0]), float(coef_y[1]), float(coef_y[2])),
        width=width,
        height=height,
    )


def smooth_gaze(
    previous: tuple[float, float] | None,
    current: tuple[int, int],
    alpha: float = 0.45,
) -> tuple[float, float]:
    if previous is None:
        return float(current[0]), float(current[1])
    keep = 1.0 - alpha
    return (
        previous[0] * keep + current[0] * alpha,
        previous[1] * keep + current[1] * alpha,
    )


def pupil_ratio(gray: np.ndarray) -> tuple[float, float] | None:
    """Центр тёмного пятна внутри глаза, доли ширины и высоты фрагмента."""
    measured = _pupil_spot(gray)
    if measured is None:
        return None
    return measured[0]


def _pupil_spot(gray: np.ndarray) -> tuple[tuple[float, float], float] | None:
    """Центр пятна и доля его площади в том же ROI, что считает pupil_ratio."""
    if gray.ndim != 2 or gray.size == 0:
        return None
    height, width = gray.shape
    if height < 8 or width < 8:
        return None
    margin_y = max(1, height // 6)
    margin_x = max(1, width // 8)
    if margin_y * 2 >= height or margin_x * 2 >= width:
        return None
    roi = gray[margin_y : height - margin_y, margin_x : width - margin_x]
    floor = float(np.min(roi))
    # Порог от самого тёмного пикселя, а не от доли площади: зрачок может быть меньше 8% глаза
    spread = float(np.percentile(roi, 50)) - floor
    if spread < 12.0:
        return None
    mask = roi <= floor + 0.35 * spread
    ys, xs = np.nonzero(mask)
    if xs.size < 4 or xs.size > 0.45 * roi.size:
        return None
    point = (
        float(xs.mean() + margin_x) / width,
        float(ys.mean() + margin_y) / height,
    )
    return point, float(xs.size) / float(roi.size)


def pick_eyes(
    eyes: list[tuple[int, int, int, int]] | np.ndarray,
    face_w: int,
    face_h: int,
) -> list[tuple[int, int, int, int]]:
    """До двух глаз: крупные, не брови на всю высоту лица и не один и тот же глаз дважды."""
    order = sorted(eyes, key=lambda item: int(item[2]) * int(item[3]), reverse=True)
    picked: list[tuple[int, int, int, int]] = []
    for raw in order:
        ex, ey, ew, eh = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
        if ew < face_w * 0.12 or eh > face_h * 0.55 or ew <= 0 or eh <= 0:
            continue
        center = ex + ew / 2.0
        if any(abs(center - (px + pw / 2.0)) < face_w * 0.18 for px, _py, pw, _ph in picked):
            continue
        picked.append((ex, ey, ew, eh))
        if len(picked) == 2:
            break
    return picked


def iris_ratio(landmarks) -> tuple[float, float] | None:
    """Доля радужки между углами и веками. Оба глаза считаются слева направо по кадру."""
    if len(landmarks) <= _IRIS_RIGHT:
        return None
    ratios = []
    for iris, corners, lids in (
        (_IRIS_LEFT, _LEFT_CORNERS, _LEFT_LIDS),
        (_IRIS_RIGHT, _RIGHT_CORNERS, _RIGHT_LIDS),
    ):
        ratio = _one_eye(landmarks, iris, corners[0], corners[1], lids[0], lids[1])
        if ratio is not None:
            ratios.append(ratio)
    if not ratios:
        return None
    return (
        sum(item[0] for item in ratios) / len(ratios),
        sum(item[1] for item in ratios) / len(ratios),
    )


def tobii_gaze_point(sample: dict) -> tuple[float, float] | None:
    """Средняя валидная точка Tobii на экране, доли 0..1."""
    points: list[tuple[float, float]] = []
    for side in ("left", "right"):
        if not sample.get(f"{side}_gaze_point_validity"):
            continue
        position = sample.get(f"{side}_gaze_point_on_display_area")
        if not position or len(position) < 2:
            continue
        x_value, y_value = float(position[0]), float(position[1])
        if math.isfinite(x_value) and math.isfinite(y_value):
            points.append((x_value, y_value))
    if not points:
        return None
    return (
        sum(item[0] for item in points) / len(points),
        sum(item[1] for item in points) / len(points),
    )


def open_tracker(name: str, camera: int = 0, model: Path | None = None):
    if name == "webcam":
        tracker = WebcamTracker(camera)
    elif name == "mediapipe":
        tracker = MediaPipeTracker(camera, model)
    elif name == "tobii":
        tracker = TobiiTracker()
    else:
        raise ValueError("Трекер: webcam, mediapipe или tobii")
    try:
        tracker.open()
    except Exception:
        tracker.close()
        raise
    return tracker


def pupils_in_face(gray: np.ndarray, face) -> tuple[float, float] | None:
    """Доля зрачка в окне вокруг каждого глаза. face — строка YuNet: x, y, w, h и точки глаз."""
    return _face_track(gray, face).point


class WebcamTracker:
    """Зрачок по веб-камере. read() — доли внутри глаза, не точка экрана."""

    def __init__(self, camera: int) -> None:
        self.camera = camera
        self.label = f"webcam {camera}"
        self._cap = None
        self._face = None
        self._eye = None
        self._yunet = None
        self._cv2 = None

    def open(self) -> None:
        cv2 = import_cv2()
        self._cv2 = cv2
        if _haar_ready(cv2):
            root = cv2.data.haarcascades
            face = cv2.CascadeClassifier(root + "haarcascade_frontalface_default.xml")
            eye = cv2.CascadeClassifier(root + "haarcascade_eye.xml")
            if face.empty() or eye.empty():
                raise RuntimeError("В OpenCV нет каскадов лица и глаз")
            self._face = face
            self._eye = eye
        elif hasattr(cv2, "FaceDetectorYN"):
            path = _ensure_yunet()
            self._yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 240))
            self.label = f"webcam {self.camera}, yunet"
        else:
            raise RuntimeError(
                "В этой сборке OpenCV нет детектора лица. "
                "Поставьте opencv-python либо запустите --tracker mediapipe или tobii."
            )
        self._cap = open_camera(camera_index=self.camera)

    def read(self) -> tuple[float, float] | None:
        return self.read_sample().point

    def read_sample(self) -> TrackSample:
        if self._cap is None or self._cv2 is None:
            return _NO_TRACK
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return _NO_TRACK
        if self._yunet is not None:
            return self._sample_yunet(frame)
        if self._face is None or self._eye is None:
            return _NO_TRACK
        return self._sample_haar(frame)

    def _sample_haar(self, frame: np.ndarray) -> TrackSample:
        gray = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
        faces = self._face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if faces is None or len(faces) == 0:
            return _NO_TRACK
        x_pos, y_pos, width, height = max(faces, key=lambda item: int(item[2]) * int(item[3]))
        x_pos, y_pos, width, height = int(x_pos), int(y_pos), int(width), int(height)
        upper = gray[y_pos : y_pos + int(height * 0.65), x_pos : x_pos + width]
        if upper.size == 0:
            return _NO_TRACK
        detected = self._eye.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=4, minSize=(18, 18))
        if detected is None or len(detected) == 0:
            return _NO_TRACK
        points: list[tuple[float, float]] = []
        areas: list[float] = []
        openings: list[float] = []
        limit_y, limit_x = upper.shape[:2]
        for ex, ey, ew, eh in pick_eyes(detected, width, height):
            opening = _openness_hw(eh, ew)
            if opening is not None:
                openings.append(opening)
            patch = upper[ey : min(ey + eh, limit_y), ex : min(ex + ew, limit_x)]
            measured = _pupil_spot(patch)
            if measured is not None:
                points.append(measured[0])
                areas.append(measured[1])
        return _track_from_parts(points, areas, openings)

    def _sample_yunet(self, frame: np.ndarray) -> TrackSample:
        height, width = frame.shape[:2]
        self._yunet.setInputSize((width, height))
        _count, faces = self._yunet.detect(frame)
        if faces is None or len(faces) == 0:
            return _NO_TRACK
        face = max(faces, key=lambda row: float(row[2]) * float(row[3]))
        gray = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
        return _face_track(gray, face)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class MediaPipeTracker:
    """Радужка MediaPipe. read() — доля между углами глаза, дальше её калибруют."""

    def __init__(self, camera: int, model: Path | None) -> None:
        self.camera = camera
        self.model = model
        self.label = f"mediapipe {camera}"
        self._cap = None
        self._backend = None
        self._cv2 = None

    def open(self) -> None:
        self._cv2 = import_cv2()
        self._backend = _open_landmarker(self.model)
        self._cap = open_camera(camera_index=self.camera)

    def read(self) -> tuple[float, float] | None:
        return self.read_sample().point

    def read_sample(self) -> TrackSample:
        if self._cap is None or self._backend is None or self._cv2 is None:
            return _NO_TRACK
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return _NO_TRACK
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        landmarks = self._backend.landmarks(np.ascontiguousarray(rgb))
        if landmarks is None:
            return _NO_TRACK
        return _landmark_sample(landmarks)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._backend is not None:
            self._backend.close()
            self._backend = None


class TobiiTracker:
    """Tobii Pro SDK. read() — доля экрана, уже в координатах монитора."""

    def __init__(self) -> None:
        self.label = "tobii"
        self._tracker = None
        self._gaze_sample: dict | None = None

    def open(self) -> None:
        try:
            import tobii_research as tr
        except ImportError as exc:
            raise RuntimeError(
                "Для --tracker tobii нужен пакет tobii-research: py -3 -m pip install tobii-research"
            ) from exc
        found = tr.find_all_eyetrackers()
        if not found:
            raise RuntimeError(
                "Айтрекер Tobii не найден. Проверьте кабель и Tobii Pro Eye Tracker Manager."
            )
        tracker = found[0]
        model = getattr(tracker, "model", "")
        serial = getattr(tracker, "serial_number", "")
        self.label = f"tobii {model} {serial}".strip()
        tracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, self._on_gaze, as_dictionary=True)
        self._tracker = tracker

    def read(self) -> tuple[float, float] | None:
        return self.read_sample().point

    def read_sample(self) -> TrackSample:
        sample = self._gaze_sample
        if sample is None:
            return _NO_TRACK
        return TrackSample(tobii_gaze_point(sample), None, _tobii_pupil(sample), None)

    def close(self) -> None:
        tracker = self._tracker
        self._tracker = None
        if tracker is None:
            return
        import tobii_research as tr

        tracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, self._on_gaze)

    def _on_gaze(self, sample: dict) -> None:
        self._gaze_sample = dict(sample)


def import_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Для съёмки взгляда нужен opencv-python: py -3 -m pip install opencv-python"
        ) from exc
    return cv2


def open_camera(camera_index: int, fps: float | None = None):
    cv2 = import_cv2()
    capture = None
    if sys.platform == "win32":
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = None
    if capture is None:
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Веб-камера {camera_index} не открылась")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if fps:
        # Запрос, не гарантия: устройство может оставить свою частоту.
        capture.set(cv2.CAP_PROP_FPS, fps)
    for _ in range(5):
        capture.read()
    return capture


def _one_eye(landmarks, iris: int, corner_a: int, corner_b: int, top: int, bottom: int):
    ax = float(landmarks[corner_a].x)
    bx = float(landmarks[corner_b].x)
    left_x, right_x = (ax, bx) if ax <= bx else (bx, ax)
    span_x = right_x - left_x
    top_y = float(landmarks[top].y)
    bottom_y = float(landmarks[bottom].y)
    span_y = bottom_y - top_y
    if span_x < 1e-4 or abs(span_y) < 1e-4:
        return None
    return (
        (float(landmarks[iris].x) - left_x) / span_x,
        (float(landmarks[iris].y) - top_y) / span_y,
    )


def _haar_ready(cv2) -> bool:
    if not hasattr(cv2, "CascadeClassifier"):
        return False
    root = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if not root:
        return False
    return os.path.isfile(root + "haarcascade_frontalface_default.xml") and os.path.isfile(
        root + "haarcascade_eye.xml"
    )


def _eye_on_face(eye_x: float, eye_y: float, face_x: float, face_y: float, face_w: float, face_h: float) -> bool:
    if not math.isfinite(eye_x) or not math.isfinite(eye_y):
        return False
    return (face_x - 0.15 * face_w) <= eye_x <= (face_x + 1.15 * face_w) and (
        face_y - 0.15 * face_h
    ) <= eye_y <= (face_y + 1.15 * face_h)


def _eye_patch(gray: np.ndarray, eye_x: float, eye_y: float, face_w: float) -> np.ndarray | None:
    half = max(8, int(face_w * 0.12))
    height, width = gray.shape
    x0 = max(0, int(round(eye_x)) - half)
    y0 = max(0, int(round(eye_y)) - half)
    x1 = min(width, int(round(eye_x)) + half)
    y1 = min(height, int(round(eye_y)) + half)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return gray[y0:y1, x0:x1]


def _openness_hw(height: float, width: float) -> float | None:
    if width <= 0 or height <= 0 or not math.isfinite(height) or not math.isfinite(width):
        return None
    return float(min(1.0, max(0.0, (height / width) / 0.5)))


def _blink_flag(openness: float | None) -> bool | None:
    if openness is None:
        return None
    return openness < LOW_OPEN


def _mean_point(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    if not points:
        return None
    return (
        sum(item[0] for item in points) / len(points),
        sum(item[1] for item in points) / len(points),
    )


def _track_from_parts(
    points: list[tuple[float, float]],
    areas: list[float],
    openings: list[float],
) -> TrackSample:
    point = _mean_point(points)
    pupil = sum(areas) / len(areas) if areas else None
    openness = sum(openings) / len(openings) if openings else None
    return TrackSample(point, openness, pupil, _blink_flag(openness))


def track_detected_face(gray: np.ndarray, face) -> TrackSample:
    """Лицо YuNet: точка — доля кадра. Нет тёмного зрачка — глаз считаем прикрытым.

    Квадрат вокруг точки глаза всегда одной формы, поэтому открытость из его
    сторон не видна. Пятно зрачка есть у открытого глаза и пропадает у закрытого.
    """
    if gray.ndim != 2 or len(face) < 8:
        return _NO_TRACK
    frame_h, frame_w = gray.shape
    face_x, face_y, face_w, face_h = (float(face[0]), float(face[1]), float(face[2]), float(face[3]))
    if face_w < 20 or face_h < 20 or frame_w < 20 or frame_h < 20:
        return _NO_TRACK
    points: list[tuple[float, float]] = []
    areas: list[float] = []
    openings: list[float] = []
    half = max(8, int(face_w * 0.12))
    for index in (4, 6):
        eye_x, eye_y = float(face[index]), float(face[index + 1])
        if not _eye_on_face(eye_x, eye_y, face_x, face_y, face_w, face_h):
            continue
        x0 = max(0, int(round(eye_x)) - half)
        y0 = max(0, int(round(eye_y)) - half)
        x1 = min(frame_w, int(round(eye_x)) + half)
        y1 = min(frame_h, int(round(eye_y)) + half)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        patch = gray[y0:y1, x0:x1]
        measured = _pupil_spot(patch)
        if measured is None:
            openings.append(LOW_OPEN * 0.5)
            points.append((eye_x / frame_w, eye_y / frame_h))
            continue
        areas.append(measured[1])
        openings.append(0.8)
        pupil_x = x0 + measured[0][0] * (x1 - x0)
        pupil_y = y0 + measured[0][1] * (y1 - y0)
        points.append((pupil_x / frame_w, pupil_y / frame_h))
    return _track_from_parts(points, areas, openings)


def make_frame_tracker(cv2):
    """Детектор кадра для роликов, где нет каскадов Хаара. На вход — BGR."""
    path = _ensure_yunet()
    detector = cv2.FaceDetectorYN.create(str(path), "", (320, 240))

    def detect(frame: np.ndarray) -> TrackSample:
        height, width = frame.shape[:2]
        if width > 320:
            scale = 320.0 / float(width)
            frame = cv2.resize(frame, (320, max(1, int(round(height * scale)))))
        detector.setInputSize((frame.shape[1], frame.shape[0]))
        _count, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            return _NO_TRACK
        face = max(faces, key=lambda row: float(row[2]) * float(row[3]))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return track_detected_face(gray, face)

    return detect


def _face_track(gray: np.ndarray, face) -> TrackSample:
    if gray.ndim != 2 or len(face) < 8:
        return _NO_TRACK
    face_x, face_y, face_w, face_h = (float(face[0]), float(face[1]), float(face[2]), float(face[3]))
    if face_w < 20 or face_h < 20:
        return _NO_TRACK
    points: list[tuple[float, float]] = []
    areas: list[float] = []
    openings: list[float] = []
    for index in (4, 6):
        eye_x, eye_y = float(face[index]), float(face[index + 1])
        if not _eye_on_face(eye_x, eye_y, face_x, face_y, face_w, face_h):
            continue
        patch = _eye_patch(gray, eye_x, eye_y, face_w)
        if patch is None:
            continue
        opening = _openness_hw(float(patch.shape[0]), float(patch.shape[1]))
        if opening is not None:
            openings.append(opening)
        measured = _pupil_spot(patch)
        if measured is not None:
            points.append(measured[0])
            areas.append(measured[1])
    return _track_from_parts(points, areas, openings)


def _landmark_sample(landmarks) -> TrackSample:
    openness = _mean_openness(landmarks)
    return TrackSample(iris_ratio(landmarks), openness, _mean_iris_radius(landmarks), _blink_flag(openness))


def _eye_aspect(landmarks, corners: tuple[int, int], lids: tuple[int, int]) -> float | None:
    needed = max(corners[0], corners[1], lids[0], lids[1])
    if len(landmarks) <= needed:
        return None
    ax = float(landmarks[corners[0]].x)
    ay = float(landmarks[corners[0]].y)
    bx = float(landmarks[corners[1]].x)
    by = float(landmarks[corners[1]].y)
    width = math.hypot(bx - ax, by - ay)
    if width < 1e-4 or not math.isfinite(width):
        return None
    tx = float(landmarks[lids[0]].x)
    ty = float(landmarks[lids[0]].y)
    ux = float(landmarks[lids[1]].x)
    uy = float(landmarks[lids[1]].y)
    height = math.hypot(ux - tx, uy - ty)
    if not math.isfinite(height):
        return None
    return height / width


def _mean_openness(landmarks) -> float | None:
    aspects: list[float] = []
    for corners, lids in ((_LEFT_CORNERS, _LEFT_LIDS), (_RIGHT_CORNERS, _RIGHT_LIDS)):
        aspect = _eye_aspect(landmarks, corners, lids)
        if aspect is not None:
            aspects.append(aspect)
    if not aspects:
        return None
    return float(min(1.0, max(0.0, (sum(aspects) / len(aspects)) / 0.3)))


def _iris_radius_ratio(
    landmarks,
    center: int,
    ring: tuple[int, ...],
    corners: tuple[int, int],
) -> float | None:
    needed = max((center, *ring, corners[0], corners[1]))
    if len(landmarks) <= needed:
        return None
    ax = float(landmarks[corners[0]].x)
    ay = float(landmarks[corners[0]].y)
    bx = float(landmarks[corners[1]].x)
    by = float(landmarks[corners[1]].y)
    width = math.hypot(bx - ax, by - ay)
    if width < 1e-4 or not math.isfinite(width):
        return None
    cx = float(landmarks[center].x)
    cy = float(landmarks[center].y)
    radii: list[float] = []
    for index in ring:
        radius = math.hypot(float(landmarks[index].x) - cx, float(landmarks[index].y) - cy)
        if math.isfinite(radius):
            radii.append(radius)
    if not radii:
        return None
    return (sum(radii) / len(radii)) / width


def _mean_iris_radius(landmarks) -> float | None:
    ratios: list[float] = []
    for center, ring, corners in (
        (_IRIS_LEFT, _LEFT_IRIS_RING, _LEFT_CORNERS),
        (_IRIS_RIGHT, _RIGHT_IRIS_RING, _RIGHT_CORNERS),
    ):
        ratio = _iris_radius_ratio(landmarks, center, ring, corners)
        if ratio is not None:
            ratios.append(ratio)
    if not ratios:
        return None
    return sum(ratios) / len(ratios)


def _tobii_pupil(sample: dict) -> float | None:
    diameters: list[float] = []
    for side in ("left", "right"):
        if not sample.get(f"{side}_pupil_validity"):
            continue
        raw = sample.get(f"{side}_pupil_diameter")
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            diameters.append(value)
    if not diameters:
        return None
    return sum(diameters) / len(diameters)


def _ensure_yunet() -> Path:
    path = _cache_dir() / "face_detection_yunet_2023mar.onnx"
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю детектор лица OpenCV: {path}")
    try:
        urllib.request.urlretrieve(_YUNET_URL, path)
    except (OSError, urllib.error.URLError) as exc:
        if path.is_file():
            path.unlink()
        raise RuntimeError(
            "Не удалось скачать face_detection_yunet_2023mar.onnx. "
            f"Скачайте файл сами и положите его в {path}. Адрес: {_YUNET_URL}"
        ) from exc
    if not path.is_file() or path.stat().st_size < 100_000:
        if path.is_file():
            path.unlink()
        raise RuntimeError("Файл детектора лица OpenCV скачался не полностью")
    return path


def _cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "object_concentration"


def _model_cache(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Модель MediaPipe не найдена: {explicit}")
        return explicit
    return _cache_dir() / "face_landmarker.task"


def _ensure_model(explicit: Path | None) -> Path:
    path = _model_cache(explicit)
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю модель MediaPipe: {path}")
    try:
        urllib.request.urlretrieve(_MODEL_URL, path)
    except (OSError, urllib.error.URLError) as exc:
        if path.is_file():
            path.unlink()
        raise RuntimeError(
            "Не удалось скачать face_landmarker.task. Скачайте файл и передайте путь в --model. "
            f"Адрес: {_MODEL_URL}"
        ) from exc
    if not path.is_file() or path.stat().st_size < 100_000:
        if path.is_file():
            path.unlink()
        raise RuntimeError("Файл модели MediaPipe скачался не полностью")
    return path


class _LegacyMesh:
    def __init__(self, mesh) -> None:
        self._mesh = mesh

    def landmarks(self, rgb: np.ndarray):
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        return result.multi_face_landmarks[0].landmark

    def close(self) -> None:
        self._mesh.close()


class _TasksLandmarker:
    def __init__(self, landmarker, mp) -> None:
        self._landmarker = landmarker
        self._mp = mp

    def landmarks(self, rgb: np.ndarray):
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    def close(self) -> None:
        self._landmarker.close()


def _open_landmarker(model: Path | None):
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Для --tracker mediapipe нужен пакет mediapipe: py -3 -m pip install mediapipe"
        ) from exc
    solutions = getattr(mp, "solutions", None)
    face_mesh = getattr(solutions, "face_mesh", None) if solutions is not None else None
    if face_mesh is not None:
        mesh = face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )
        return _LegacyMesh(mesh)
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError(
            "Эта сборка mediapipe без Face Landmarker. Поставьте mediapipe>=0.10.14 "
            "или передайте модель через --model после обновления пакета."
        ) from exc
    path = _ensure_model(model)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return _TasksLandmarker(vision.FaceLandmarker.create_from_options(options), mp)
