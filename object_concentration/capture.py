"""Показ ролика и запись взгляда в CSV, который читает measure.

Калибровка обязательна для веб-камеры: зрачок и радужка — это положение
внутри глаза, а не пиксель кадра. Для Tobii её можно пропустить: ролик
растягивается на весь экран, а точка трекера берётся как доля экрана.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from object_concentration.features import EyeSample
from object_concentration.gaze import gaze_path_for, write_eye_table, write_gaze
from object_concentration.generate import draw_gaze
from object_concentration.state_report import assess, format_state_line
from object_concentration.track import (
    GazeMap,
    fit_gaze_map,
    identity_map,
    import_cv2,
    open_tracker,
    smooth_gaze,
)
from object_concentration.video import read_video, video_fps

# Доли кадра: центр и четыре угла поля, куда человек смотрит при калибровке
CALIBRATION_FRACTIONS = (
    (0.50, 0.50),
    (0.18, 0.22),
    (0.82, 0.22),
    (0.18, 0.78),
    (0.82, 0.78),
)

_QUIT = frozenset({27, ord("q"), ord("Q")})


class CaptureAborted(RuntimeError):
    """Человек закрыл окно или нажал Q / Esc. CSV в этом случае не пишется."""


@dataclass(frozen=True)
class CaptureResult:
    path: Path
    frames: int
    lost: int
    tracker: str


def capture_gaze(
    video: str | Path,
    output: str | Path | None = None,
    camera: int = 0,
    tracker_name: str = "webcam",
    fps: float | None = None,
    calibrate: bool = True,
    model: str | Path | None = None,
    fullscreen: bool = True,
) -> CaptureResult:
    if tracker_name not in {"webcam", "mediapipe", "tobii"}:
        raise ValueError("Трекер: webcam, mediapipe или tobii")
    if not calibrate and tracker_name != "tobii":
        raise ValueError(
            "Без калибровки точку на кадре отдаёт только Tobii в полноэкранном режиме. "
            "Для веб-камеры уберите --no-calibrate."
        )
    video_path = Path(video)
    frames = read_video(video_path)
    rate = video_fps(video_path) if fps is None else float(fps)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Частота кадров должна быть положительной")
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("Все кадры ролика должны быть одного размера")
    height, width = frames[0].shape[:2]
    gaze_file = Path(output) if output is not None else gaze_path_for(video_path)
    model_path = None if model is None else Path(model)

    tracker = open_tracker(tracker_name, camera=camera, model=model_path)
    cv2 = None
    window = "gaze"
    _raise_if_quit.seen = False
    try:
        cv2 = import_cv2()
        # Без калибровки точка Tobii — доля экрана, поэтому ролик обязан занять весь монитор
        use_fullscreen = fullscreen or not calibrate
        preview = _background(frames[0]) if calibrate else frames[0]
        _open_window(cv2, window, preview, use_fullscreen)
        if calibrate:
            print(f"Трекер: {tracker.label}")
            if use_fullscreen:
                print("Калибровка и ролик на весь экран.")
            print("Калибровка: смотрите на красную точку и нажимайте пробел. Выход — Q или Esc.")
            gaze_map = _calibrate(cv2, tracker, frames[0], window)
        else:
            gaze_map = identity_map(width, height)
            print(f"Трекер: {tracker.label}. Калибровки нет, ролик на весь экран.")
        print("Запись взгляда. Q или Esc прерывают её и не сохраняют CSV.")
        gazes, lost, channels = _play(cv2, tracker, frames, window, gaze_map, rate)
        _publish_gaze(gaze_file, gazes, channels, rate)
        result = CaptureResult(path=gaze_file, frames=len(gazes), lost=lost, tracker=tracker.label)
    finally:
        try:
            tracker.close()
        except Exception as exc:
            print(str(exc), file=sys.stderr)
        _cover_screen.active = False
        if cv2 is not None:
            cv2.destroyAllWindows()
    return result


def resolve_point(
    ratio: tuple[float, float] | None,
    gaze_map: GazeMap,
    smoothed: tuple[float, float] | None,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[float, float] | None, int]:
    """Пиксель кадра, новое сглаженное положение и 1, если трекер в этот кадр молчал."""
    if ratio is not None:
        mapped = gaze_map.apply(ratio[0], ratio[1])
        if mapped is not None:
            updated = smooth_gaze(smoothed, mapped)
            return (int(round(updated[0])), int(round(updated[1]))), updated, 0
    if smoothed is None:
        return (width // 2, height // 2), None, 1
    return (int(round(smoothed[0])), int(round(smoothed[1]))), smoothed, 1


def _enable_dpi() -> None:
    """Без этого размер монитора считается в «логических» пикселях и окно не закрывает экран."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                return


def cover_pygame() -> None:
    """Растягивает окно Pygame на монитор устройства, если осталась рамка."""
    if sys.platform != "win32":
        return
    try:
        import pygame
        hwnd = pygame.display.get_wm_info().get("window")
    except Exception:
        return
    if hwnd:
        _cover_hwnd(hwnd)


def _cover_screen(window: str) -> None:
    """Убирает рамку OpenCV и растягивает окно на монитор, где оно уже показано."""
    if not getattr(_cover_screen, "active", False) or sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    hwnd = user32.FindWindowW(None, window)
    if hwnd:
        _cover_hwnd(hwnd)


def _cover_hwnd(hwnd) -> None:
    """Убирает заголовок и ставит окно на весь монитор, где оно уже показано."""
    if sys.platform != "win32" or not hwnd:
        return
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    class _Rect(ctypes.Structure):
        _fields_ = (
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        )

    class _MonitorInfo(ctypes.Structure):
        _fields_ = (
            ("cbSize", ctypes.c_ulong),
            ("rcMonitor", _Rect),
            ("rcWork", _Rect),
            ("dwFlags", ctypes.c_ulong),
        )

    user32.MonitorFromWindow.argtypes = [wintypes.HWND, ctypes.c_uint]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)]
    user32.GetMonitorInfoW.restype = ctypes.c_bool
    info = _MonitorInfo()
    info.cbSize = ctypes.sizeof(_MonitorInfo)
    monitor = user32.MonitorFromWindow(hwnd, 2)
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return
    target = info.rcMonitor
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_Rect)]
    current = _Rect()
    user32.GetWindowRect(hwnd, ctypes.byref(current))
    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    get_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_long.restype = ctypes.c_ssize_t
    caption = 0x00C00000
    thick = 0x00040000
    border = 0x00800000
    style = get_long(hwnd, -16)
    already = (
        abs(current.left - target.left) <= 2
        and abs(current.top - target.top) <= 2
        and abs(current.right - target.right) <= 2
        and abs(current.bottom - target.bottom) <= 2
        and not (style & caption)
    )
    if already:
        return
    set_long(hwnd, -16, style & ~caption & ~thick & ~border)
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    user32.SetWindowPos(
        hwnd,
        wintypes.HWND(-1),
        target.left,
        target.top,
        target.right - target.left,
        target.bottom - target.top,
        0x0020 | 0x0040,
    )


_cover_screen.active = False


def _open_window(cv2, window: str, preview: np.ndarray, fullscreen: bool) -> None:
    _enable_dpi()
    # AUTOSIZE держит окно размером с кадр. Для разворота нужно обычное окно.
    cv2.namedWindow(window, cv2.WINDOW_NORMAL if fullscreen else cv2.WINDOW_AUTOSIZE)
    _cover_screen.active = fullscreen
    _blit(cv2, window, preview, None, "")
    cv2.waitKey(1)
    if fullscreen:
        # Свойства OpenCV на Windows часто оставляют заголовок и размер кадра.
        # Следом окно вручную растягивается на монитор, и это повторяется при каждой отрисовке.
        try:
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except cv2.error:
            pass
        _cover_screen(window)
        cv2.waitKey(1)


def _calibrate(cv2, tracker, frame: np.ndarray, window: str) -> GazeMap:
    height, width = frame.shape[:2]
    background = _background(frame)
    samples: list[tuple[float, float, float, float]] = []
    total = len(CALIBRATION_FRACTIONS)
    for index, (fraction_x, fraction_y) in enumerate(CALIBRATION_FRACTIONS, start=1):
        pixel_x = int(round(fraction_x * (width - 1)))
        pixel_y = int(round(fraction_y * (height - 1)))
        print(f"Калибровка, точка {index} из {total}.")
        ignore_space_until = time.perf_counter() + 0.25
        while True:
            _blit(cv2, window, background, (pixel_x, pixel_y), f"{index}/{total}  look, then SPACE")
            key = cv2.waitKey(1)
            _raise_if_quit(cv2, window, key)
            tracker.read()
            if (key & 0xFF) != 32 or time.perf_counter() < ignore_space_until:
                continue
            ratio = _collect_ratio(
                cv2,
                tracker,
                window,
                background,
                (pixel_x, pixel_y),
                f"{index}/{total}  hold still",
            )
            if ratio is None:
                print("Взгляд не пойман. Ещё раз на ту же точку.")
                continue
            samples.append((ratio[0], ratio[1], float(pixel_x), float(pixel_y)))
            break
    return fit_gaze_map(samples, width, height)


def _collect_ratio(cv2, tracker, window, background, dot, text: str, seconds: float = 1.2, minimum: int = 4):
    readings: list[tuple[float, float]] = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        _blit(cv2, window, background, dot, text)
        _raise_if_quit(cv2, window, cv2.waitKey(1))
        ratio = tracker.read()
        if ratio is not None:
            readings.append(ratio)
    if len(readings) < minimum:
        return None
    return (
        sum(item[0] for item in readings) / len(readings),
        sum(item[1] for item in readings) / len(readings),
    )


def _play(cv2, tracker, frames: list[np.ndarray], window: str, gaze_map: GazeMap, fps: float):
    height, width = frames[0].shape[:2]
    gazes: list[tuple[int, int]] = []
    misses: list[bool] = []
    channels: list[tuple[float | None, float | None, bool | None]] = []
    smoothed: tuple[float, float] | None = None
    started = time.perf_counter()
    live: list[EyeSample] = []
    next_report = started + 1.0
    for index, frame in enumerate(frames):
        ratio, openness, pupil, blink, next_report = _track_until(
            cv2,
            tracker,
            window,
            frame,
            gaze_map,
            started + (index + 1) / fps,
            live,
            started,
            next_report,
        )
        point, smoothed, missed = resolve_point(ratio, gaze_map, smoothed, width, height)
        gazes.append(point)
        misses.append(bool(missed))
        channels.append((openness, pupil, blink))
    return _fill_leading(gazes, misses), sum(misses), channels


def _track_until(
    cv2,
    tracker,
    window: str,
    frame: np.ndarray,
    gaze_map: GazeMap,
    deadline: float,
    live: list[EyeSample],
    started: float,
    next_report: float,
):
    """Последнее показание, пока на экране именно этот кадр. Крестик — сырая точка, в CSV попадёт сглаженная."""
    ratio = None
    openness: float | None = None
    pupil: float | None = None
    blink: bool | None = None
    while True:
        preview = frame
        if ratio is not None:
            mapped = gaze_map.apply(ratio[0], ratio[1])
            if mapped is not None:
                preview = draw_gaze(frame, mapped[0], mapped[1])
        _blit(cv2, window, preview, None, "REC   Q stop")
        point, sample_open, sample_pupil, sample_blink = _poll_tracker(tracker)
        if point is not None:
            ratio = point
        # Промах трекера не стирает уже снятые на этом кадре зрачок, веко и моргание.
        if (
            point is not None
            or sample_open is not None
            or sample_pupil is not None
            or sample_blink is not None
        ):
            openness, pupil, blink = sample_open, sample_pupil, sample_blink
        _remember_eye(live, started, point, gaze_map, sample_open, sample_pupil, sample_blink)
        next_report = _emit_state(live, next_report)
        remaining_ms = int((deadline - time.perf_counter()) * 1000)
        # waitKey нужен и на опоздавшем кадре: иначе окно не обновляется и Q не читается
        if remaining_ms <= 0:
            key = cv2.waitKey(1)
        else:
            key = cv2.waitKey(min(15, remaining_ms))
        _raise_if_quit(cv2, window, key)
        if remaining_ms <= 0:
            return ratio, openness, pupil, blink, next_report


def _poll_tracker(tracker):
    """Точка как у read(). Если есть read_sample(), камеру второй раз не открываем."""
    read_sample = getattr(tracker, "read_sample", None)
    if callable(read_sample):
        sample = read_sample()
        return sample.point, sample.openness, sample.pupil, sample.blink
    return tracker.read(), None, None, None


def _remember_eye(live, started, point, gaze_map, openness, pupil, blink) -> None:
    """Сэмпл живого ряда: секунды от старта ролика, не номер кадра."""
    x_value = None
    y_value = None
    valid = False
    if point is not None:
        mapped = gaze_map.apply(point[0], point[1])
        if mapped is not None:
            x_value = float(mapped[0])
            y_value = float(mapped[1])
            valid = True
    live.append(
        EyeSample(
            t=time.perf_counter() - started,
            x=x_value,
            y=y_value,
            valid=valid,
            openness=openness,
            pupil=pupil,
            blink=blink,
        )
    )


def _covering_ten_seconds(samples: list[EyeSample]) -> list[EyeSample]:
    """Живые часы не стоят на сетке кадра.

    Окно берётся, только если у хвоста есть точка почти ровно на «сейчас минус 10 с».
    Запись уже длиннее 10 с, а ближайшее показание рядом — копируется на эту границу.
    """
    finite = [sample for sample in samples if math.isfinite(sample.t)]
    if len(finite) < 2:
        return samples
    last = max(sample.t for sample in finite)
    first = min(sample.t for sample in finite)
    if last - first < 10.0 - 1e-6:
        return samples
    anchor = last - 10.0
    if any(abs(sample.t - anchor) <= 1e-6 for sample in finite):
        return samples
    nearest = min(finite, key=lambda sample: abs(sample.t - anchor))
    # Дальше пятой доли секунды это уже дырка в записи, а не шаг опроса.
    if abs(nearest.t - anchor) > 0.2:
        return samples
    return samples + [
        EyeSample(
            t=anchor,
            x=nearest.x,
            y=nearest.y,
            valid=nearest.valid,
            openness=nearest.openness,
            pupil=nearest.pupil,
            blink=nearest.blink,
        )
    ]


def _emit_state(live: list[EyeSample], next_report: float) -> float:
    now = time.perf_counter()
    if now < next_report:
        return next_report
    print(format_state_line(assess(_covering_ten_seconds(live))))
    return now + 1.0


def _publish_gaze(
    path: Path,
    gazes: list[tuple[int, int]],
    channels: list[tuple[float | None, float | None, bool | None]],
    fps: float,
) -> None:
    """Сначала временный файл, потом замена. Обрыв записи не портит уже лежащий CSV.

    Нет зрачка, открытости и моргания ни на одном кадре — остаются столбцы frame,x,y.
    Иначе одна строка на кадр: t = номер / fps, x,y — пиксели кадра.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if any(
        openness is not None or pupil is not None or blink is not None
        for openness, pupil, blink in channels
    ):
        samples = [
            EyeSample(
                t=index / fps,
                x=float(x_pixel),
                y=float(y_pixel),
                valid=True,
                openness=openness,
                pupil=pupil,
                blink=blink,
            )
            for index, ((x_pixel, y_pixel), (openness, pupil, blink)) in enumerate(
                zip(gazes, channels)
            )
        ]
        write_eye_table(temporary, samples, fps)
    else:
        write_gaze(temporary, gazes)
    temporary.replace(path)


def _fill_leading(
    gazes: list[tuple[int, int]],
    misses: list[bool],
) -> list[tuple[int, int]]:
    """Пока трекер молчит в начале, в кадре ещё нет точки. Подставляем первую пойманную."""
    first_hit = next((index for index, missed in enumerate(misses) if not missed), None)
    if first_hit is None or first_hit == 0:
        return gazes
    filled = list(gazes)
    for index in range(first_hit):
        filled[index] = gazes[first_hit]
    return filled


def _raise_if_quit(cv2, window: str, key: int) -> None:
    if key & 0xFF in _QUIT:
        raise CaptureAborted("Съёмка прервана")
    # 0 — окно закрыли. -1 бывает, пока оно не появилось или свойство не поддерживается.
    visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
    if visible >= 1:
        _raise_if_quit.seen = True
    elif visible == 0 and getattr(_raise_if_quit, "seen", False):
        raise CaptureAborted("Съёмка прервана")


_raise_if_quit.seen = False


def _background(frame: np.ndarray) -> np.ndarray:
    image = np.full_like(frame, 255)
    height, width = frame.shape[:2]
    top = int(height * 0.12)
    bottom = int(height * 0.96)
    left = int(width * 0.01)
    right = max(left + 1, int(width * 0.99))
    image[top:bottom, left:right] = (170, 204, 150)
    return image


def _blit(cv2, window: str, rgb: np.ndarray, dot: tuple[int, int] | None, text: str) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if dot is not None:
        cv2.circle(bgr, dot, 14, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(bgr, dot, 6, (40, 40, 220), -1, lineType=cv2.LINE_AA)
    if text:
        origin = (16, 32)
        cv2.putText(bgr, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(bgr, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    try:
        cv2.imshow(window, bgr)
    except cv2.error as exc:
        raise RuntimeError(
            "Не удалось открыть окно. Съёмка взгляда запускается с рабочего стола, не из службы."
        ) from exc
    if _cover_screen.active:
        _cover_screen(window)
