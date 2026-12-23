from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from object_concentration import format_report, measure_video
from object_concentration.capture import capture_gaze
from object_concentration.detect import detect_frame
from object_concentration.exercise import add_commands, run_exercise, make_report
from object_concentration.features import EyeSample, baseline_pupil, window_features
from object_concentration.gaze import (
    format_gaze_report,
    gaze_path_for,
    read_eye_table,
    read_gaze,
    score_gaze,
)
from object_concentration.generate import generate_video
from object_concentration.research_cli import add_research_commands
from object_concentration.state_report import assess, format_state_report
from object_concentration.video import read_video, video_fps


def _gaze_file(args: argparse.Namespace) -> Path | None:
    if args.no_gaze:
        return None
    if args.gaze is not None:
        return args.gaze
    sibling = gaze_path_for(args.video)
    if sibling.is_file():
        return sibling
    return None


def _state_windows(samples: list[EyeSample]) -> int:
    """Сколько раз окно 10 с есть, если конец хвоста сдвигать к началу шагом 1 с."""
    ordered = sorted(
        (sample for sample in samples if math.isfinite(sample.t)),
        key=lambda sample: sample.t,
    )
    if not ordered:
        return 0
    baseline = baseline_pupil(samples)
    first = ordered[0].t
    last = ordered[-1].t
    if not math.isfinite(first) or not math.isfinite(last):
        return 0
    count = 0
    cursor = len(ordered)
    step = 0
    while True:
        mark = last - step
        if mark < first - 1e-9:
            break
        while cursor > 0 and ordered[cursor - 1].t > mark + 1e-9:
            cursor -= 1
        if cursor and window_features(ordered[:cursor], baseline) is not None:
            count += 1
        step += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Упражнение с двумя рукоятками и анализ движения и взгляда"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_commands(commands)
    add_research_commands(commands)

    generate = commands.add_parser("generate", help="Собрать пример видео с движением объекта")
    generate.add_argument("-o", "--output", type=Path, default=Path("object_concentration/sample.avi"))
    generate.add_argument(
        "--fps",
        type=int,
        default=3,
        help="Частота кадров. Меньше — объект медленнее едет по полю",
    )
    generate.add_argument("--preview", type=Path, default=None, help="Каталог для нескольких кадров PNG")

    capture = commands.add_parser(
        "capture",
        help="Показать видео и записать взгляд с веб-камеры или айтрекера",
    )
    capture.add_argument("video", type=Path)
    capture.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="CSV взгляда, по умолчанию рядом с видео: имя.gaze.csv",
    )
    capture.add_argument("--camera", type=int, default=0, help="Номер веб-камеры")
    capture.add_argument(
        "--tracker",
        choices=("webcam", "mediapipe", "tobii"),
        default="webcam",
        help="webcam — зрачок с веб-камеры; mediapipe — радужка; tobii — айтрекер Tobii",
    )
    capture.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Файл face_landmarker.task, если не скачивать его для MediaPipe",
    )
    capture.add_argument("--fps", type=float, default=None, help="Скорость показа, иначе из видео")
    capture.add_argument(
        "--fullscreen",
        action="store_true",
        help="Калибровка и ролик на весь экран. Так и есть, если не указан --windowed",
    )
    capture.add_argument(
        "--windowed",
        action="store_true",
        help="Оставить калибровку и ролик в обычном окне",
    )
    capture.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Только для Tobii: ролик на весь экран, взгляд как доля экрана",
    )

    measure = commands.add_parser("measure", help="Посчитать степень концентрации по видео")
    measure.add_argument("video", type=Path)
    measure.add_argument(
        "--line",
        default="middle",
        help="Целевая линия: middle или номер с нуля сверху",
    )
    measure.add_argument("--gaze", type=Path, default=None, help="CSV взгляда: frame,x,y")
    measure.add_argument(
        "--no-gaze",
        action="store_true",
        help="Считать только по объекту, даже если рядом лежит CSV взгляда",
    )
    measure.add_argument("--trace", action="store_true", help="Печатать ошибку каждого кадра")

    args = parser.parse_args(argv)
    try:
        if hasattr(args, "research_handler"):
            try:
                args.research_handler(args)
            except ImportError as exc:
                raise RuntimeError(f"Установите зависимости из requirements-research.txt: {exc}") from exc
            return 0
        if args.command in ("exercise", "report"):
            path = run_exercise(args) if args.command == "exercise" else args.session
            if path is not None:
                make_report(path, video_fps=args.video_fps)
                print(f"Отчёт: {(path / 'report.html').resolve()}")
            return 0
        if args.command == "generate":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            points = generate_video(args.output, fps=args.fps, preview_dir=args.preview)
            print(f"Кадров: {len(points)}")
            print(f"Видео: {args.output}")
            print(f"Взгляд: {gaze_path_for(args.output)}")
            return 0
        if args.command == "capture":
            result = capture_gaze(
                args.video,
                output=args.output,
                camera=args.camera,
                tracker_name=args.tracker,
                fps=args.fps,
                calibrate=not args.no_calibrate,
                model=args.model,
                fullscreen=args.fullscreen or not args.windowed,
            )
            print(f"Кадров: {result.frames}")
            print(f"Взгляд: {result.path}")
            print(f"Кадров без чтения взгляда: {result.lost}")
            print(f"Трекер: {result.tracker}")
            return 0
        if args.gaze is not None and args.no_gaze:
            raise ValueError("Укажите либо --gaze, либо --no-gaze")
        gaze_file = _gaze_file(args)
        result = measure_video(str(args.video), target=str(args.line))
        print("Режим: со взглядом" if gaze_file is not None else "Режим: без взгляда")
        print(format_report(result))
        if gaze_file is not None:
            frames = read_video(args.video)
            hits = [detect_frame(frame) for frame in frames]
            gaze = score_gaze(hits, read_gaze(gaze_file), result.target_y, result.line_spacing_px)
            print()
            print(format_gaze_report(gaze))
            eye_samples = read_eye_table(gaze_file, video_fps(args.video))
            print()
            print(format_state_report(assess(eye_samples), _state_windows(eye_samples)), end="")
        if args.trace:
            print("Кадр\tошибка_px\tна_линии")
            half = result.line_spacing_px / 2.0
            for index, error in enumerate(result.errors_px):
                if error is None:
                    print(f"{index}\tнет\tнет")
                else:
                    mark = "да" if abs(error) <= half else "нет"
                    print(f"{index}\t{error:.2f}\t{mark}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
