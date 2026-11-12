from __future__ import annotations

import argparse
import sys
from pathlib import Path

from object_concentration import format_report, measure_video
from object_concentration.detect import detect_frame
from object_concentration.gaze import format_gaze_report, gaze_path_for, read_gaze, score_gaze
from object_concentration.generate import generate_video
from object_concentration.video import read_video


def _gaze_file(args: argparse.Namespace) -> Path | None:
    if args.no_gaze:
        return None
    if args.gaze is not None:
        return args.gaze
    sibling = gaze_path_for(args.video)
    if sibling.is_file():
        return sibling
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Степень концентрации объекта, который удерживают на линии"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Собрать пример видео с движением объекта")
    generate.add_argument("-o", "--output", type=Path, default=Path("object_concentration/sample.avi"))
    generate.add_argument("--fps", type=int, default=10)
    generate.add_argument("--preview", type=Path, default=None, help="Каталог для нескольких кадров PNG")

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
        if args.command == "generate":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            points = generate_video(args.output, fps=args.fps, preview_dir=args.preview)
            print(f"Кадров: {len(points)}")
            print(f"Видео: {args.output}")
            print(f"Взгляд: {gaze_path_for(args.output)}")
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
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
