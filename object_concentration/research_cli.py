"""Команды исследователя. Анкета и группа никогда не передаются анализаторам."""

from __future__ import annotations

import os
import re
import sys
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

from .exercise import add_exercise_options, add_video_options, metadata_for
from .exercise_storage import Recorder, session_lock


def add_research_commands(commands):
    run = commands.add_parser("research", help="Провести исследовательский визит")
    add_exercise_options(run)
    run.set_defaults(research_handler=collect, input=None)
    run.add_argument("--trial", choices=("all", "fixation", "pursuit", "attention", "motor", "carriage"),
                     default="all")
    run.add_argument("--participant", help="Ранее выданный код для повторного визита")
    run.add_argument("--group", help="control, motor, pd, et либо новый код группы")
    run.add_argument("--profile", type=Path, help="Файл обезличенной анкеты JSON")
    run.add_argument("--consent", action="store_true", help="Исследователь подтверждает полученное согласие")
    run.add_argument("--demo-arm", type=int, choices=(1, 2), default=1, help="Техническая серия без диагноза")
    run.add_argument("--quick", action="store_true", help="Сокращённая техническая демонстрация")
    run.add_argument("--min-coverage-pct", type=float, default=70,
                     help="Минимальная доля пригодного времени записи взгляда, %%")
    run.add_argument("--paths", nargs="+", default=["horizontal", "vertical"],
                     choices=("horizontal", "vertical", "diagonal", "circle", "sine"))
    run.add_argument("--fixation-radius", type=int)
    run.add_argument("--fixation-position", type=float, nargs=2, metavar=("X", "Y"))
    run.add_argument("--fixation-color", type=int, nargs=3, metavar=("R", "G", "B"))
    rebuild = commands.add_parser("analyze-session", help="Пересчитать пробы по каталогу визита")
    rebuild.add_argument("visit", type=Path)
    add_video_options(rebuild)
    rebuild.set_defaults(research_handler=reanalyze)
    compare = commands.add_parser("compare-groups", help="Сравнить завершённые визиты")
    compare.add_argument("--demo", action="store_true", help="Только технические визиты")
    compare.set_defaults(research_handler=compare_groups)
    validate = commands.add_parser("validate-signals", help="Проверить измерения на известных сигналах")
    validate.set_defaults(research_handler=validate_signals)
    validate.add_argument("--seed", type=int, default=42)
    validate.add_argument("--rate", type=float, default=120)
    validate.add_argument("--seconds", type=float, default=12)
    validate.add_argument("--frequency", type=float)
    validate.add_argument("--amplitude", type=float, default=1)
    validate.add_argument("--delay-ms", type=float, default=100)
    validate.add_argument("--noise", type=float, default=.25)
    for p in (run, compare, validate):
        p.add_argument("--root", type=Path, default=Path("research"))
    for p in (run, compare):
        p.add_argument("--study", default="pilot", help="Код исследования")


def _participant(args, store):
    from .research_pipeline import read_json
    if args.participant:
        if args.group or args.profile:
            raise ValueError("При повторном визите группа и анкета берутся из реестра")
        profile = store.profile(args.participant)
        if profile["synthetic"] != args.demo or profile["study"] != args.study:
            raise ValueError("Код не соответствует исследованию или режиму")
        if profile["withdrawn"] or profile["excluded"]:
            raise ValueError("Участник не допущен")
        return args.participant
    if args.demo:
        if args.group or args.profile:
            raise ValueError("У демо нет клинической группы и анкеты. Используйте --demo-arm 1 или 2.")
        return store.register(args.study, f"demo-{args.demo_arm}", {}, False, synthetic=True)
    if sys.stdin.isatty():
        if not args.group:
            args.group = input("Код группы (control / motor / pd / et): ").strip()
        if not args.consent:
            args.consent = input("Получено информированное согласие участника? [да/нет] ").strip().lower() == "да"
    if not args.group or not args.consent:
        raise ValueError("Для нового участника нужны --group и подтверждение согласия --consent")
    profile = read_json(args.profile) if args.profile else {}
    return store.register(args.study, args.group, profile, True)


@contextmanager
def _devices(args):
    """Одна калибровка на визит, без повторного открытия камеры между пробами."""
    if args.demo:
        yield None, (1280, 720), {}
        return
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame as pg
    from .exercise_live import Live, Controls, Eyes, _enable_dpi
    with ExitStack() as stack:
        _enable_dpi()
        stack.callback(pg.quit)
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("Исследование координации")
        w, h = pg.display.get_desktop_sizes()[0]
        surface = (pg.display.set_mode((min(1280, int(.9 * w)), min(720, int(.85 * h))))
                   if args.windowed else pg.display.set_mode((0, 0), pg.FULLSCREEN))
        if not args.windowed:
            from .capture import cover_pygame
            cover_pygame()
        pg.mouse.set_visible(False)
        controls = Controls(args.input, args.axes, args.deadzone, args.sensitivity, args.invert)
        stack.callback(controls.close)
        eyes = Eyes(args.camera, args.model, research=True) if args.tracker != "none" else None
        live = Live(surface, controls, eyes)
        calibration = {}
        if eyes:
            live.message("Калибровка", [
                "Подготовка камеры и модели.",
                "Смотрите на точку и нажимайте пробел, не отводя взгляд.",
                "Держите взгляд, пока точка не сменится. Если калибровка не сойдётся, пробел повторит её.",
            ])
            stack.callback(eyes.close)
            eyes.start()
            calibration = eyes.calibrate(surface)
        yield live, surface.get_size(), calibration


def _protocol(args, size, calibration):
    meta = metadata_for(args, *size)
    meta["analysis"]["min_coverage_pct"] = args.min_coverage_pct
    meta.update(protocol_version="1.0", software_version="research-1.0",
                equipment={"raw_regular": args.demo and args.input == "joystick",
                           "camera_index": args.camera if not args.demo and args.tracker != "none" else None,
                           "versions": {p: version(p) for p in ("pygame-ce", "numpy", "scipy", "plotly")}},
                trial_selection=args.trial, time_scale=.1 if args.quick else 1.,
                calibration=calibration, pursuit_paths=args.paths, practice_seconds=args.practice_seconds,
                # Журнал предъявления нужен для измерения задержки и без экспорта MP4.
                record_display=not args.demo)
    if args.demo and args.tracker != "none":
        meta["tracker"] = "synthetic"
    for key in ("fixation_radius", "fixation_position", "fixation_color"):
        if getattr(args, key) is not None:
            meta[key] = getattr(args, key)
    return meta


def _record(folder, meta, specs, live):
    from .research_signals import simulate
    from .research_trials import run_carriage, run_trial
    name = specs[0]["name"]
    area = [0.1, .1, .9, .9] if name == "pursuit" else [.3, .25, .7, .75]
    if name == "carriage":
        area = [.08, .18, .62, .82]
    if name.startswith("fixation_"):
        x, y = specs[0]["x"] / meta["width"], specs[0]["y"] / meta["height"]
        area = [max(0, x-.2), max(0, y-.25), min(1, x+.2), min(1, y+.25)]
    trial_meta = dict(meta, research_trial=name, work_area=area, blocks=specs,
                      record_display=meta["record_display"] and name == "carriage")
    recorder = Recorder(folder / name, trial_meta)
    status = "aborted"
    try:
        if meta["synthetic"]:
            simulate(specs, trial_meta, recorder)
        elif name == "carriage":
            run_carriage(live, trial_meta, recorder)
        else:
            run_trial(live, specs, trial_meta, recorder.add)
        status = "completed"
    finally:
        recorder.close(status)


def _study(args):
    if not re.fullmatch(r"[\w-]{1,64}", args.study):
        raise ValueError("Для кода исследования используйте буквы, цифры, дефис и подчёркивание")
    from .research_store import Store
    return Store(args.root)


def collect(args):
    from .capture import CaptureAborted
    from .research_pipeline import analyze_visit, write_json
    from .research_trials import plan
    if args.quick and not args.demo:
        raise ValueError("--quick доступен только с --demo")
    if not 0 <= args.min_coverage_pct <= 100:
        raise ValueError("Минимум пригодного времени задаётся в процентах от 0 до 100")
    if args.quick:
        args.block_seconds = 3
    args.input = args.input or ("joystick" if args.demo else "keyboard")
    store = _study(args)
    pid = _participant(args, store)
    print("Код участника:", pid, flush=True)
    path = None
    try:
        with _devices(args) as (live, size, calibration):
            meta = _protocol(args, size, calibration)
            specs = plan(meta, args.trial)
            path = store.new_visit(pid, meta)
            print("Визит:", path, flush=True)
            with session_lock(path):
                status = "aborted"
                try:
                    write_json(path / "metadata.json", meta)
                    for name, batch in groupby(specs, key=lambda s: s["name"]):
                        print("Проба:", name, flush=True)
                        _record(path / "trials", meta, list(batch), live)
                    status = "completed"
                finally:
                    meta["status"] = status
                    write_json(path / "metadata.json", meta)
                    store.finish(path, status, "" if status == "completed" else "Прервано")
    except (CaptureAborted, KeyboardInterrupt):
        print("Исследование остановлено.")
        if not path or not (path / "trials").is_dir():
            return
    print("Анализ и построение отчётов…", flush=True)
    analyze_visit(path, args.video_fps)
    print("Отчёт визита:", path / "report.html")
    if (path / "report.pdf").is_file():
        print("PDF:", path / "report.pdf")


def reanalyze(args):
    from .research_pipeline import analyze_visit
    analyze_visit(args.visit, args.video_fps)
    visit = args.visit.resolve()
    print("Отчёт визита:", visit / "report.html")
    if (visit / "report.pdf").is_file():
        print("PDF:", visit / "report.pdf")


def compare_groups(args):
    from .research_pipeline import read_json, write_csv, write_json
    from .research_report import write_comparison
    from .research_statistics import compare
    store = _study(args)
    records = []
    curves = {}
    for visit in store.visits(args.study, synthetic=args.demo):
        path = visit["path"]
        if not (path / "metrics.json").is_file():
            print(f"Пропуск визита без расчёта: {path}. Выполните analyze-session.")
            continue
        data = read_json(path / "metrics.json")
        if data["synthetic"] != args.demo or data["status"] != "completed":
            raise ValueError("Статус или источник результатов не соответствует реестру")
        excluded = store.excluded_trials(path)
        data["features"] = {k: v for k, v in data["features"].items() if k.split(".")[0] not in excluded}
        if not data["features"]:
            continue
        if (path / "curves.json").is_file():
            curves[visit["visit_id"]] = {k: v for k, v in read_json(path / "curves.json").items()
                                         if k not in excluded}
        # Клиническая метка появляется впервые здесь. Анкеты не включаем в экспорт.
        records.append({k: visit[k] for k in ("participant_id", "visit_id", "group", "synthetic")}
                       | {k: data[k] for k in ("features", "input", "tracker", "order")})
    if not records:
        print("Нет завершённых визитов с рассчитанными признаками для выбранного исследования.")
        return
    stats = compare(records)
    folder = args.root.resolve() / "reports" / args.study / ("demo" if args.demo else "participants")
    folder.mkdir(parents=True, exist_ok=True)
    with session_lock(folder):
        write_json(folder / "statistics.json", stats)
        write_csv(folder / "features.csv", [
            {k: v for k, v in r.items() if k != "features"} | r["features"] for r in records])
        write_csv(folder / "statistics.csv", [dict(section=key, **row)
                  for key in ("summary", "contrasts", "paired", "correlations", "repeatability")
                  for row in stats[key]])
        write_comparison(folder, [dict(row, curves=curves.get(row["visit_id"], {}))
                                  for row in records], stats)
    print(f"Визитов: {len(records)}. Отчёт: {folder / 'comparison.html'}")


def validate_signals(args):
    from .research_pipeline import write_json
    from .research_signals import validate
    if args.seed < 0:
        raise ValueError("Для валидации нужен неотрицательный seed")
    result = validate(args)
    args.root.mkdir(parents=True, exist_ok=True)
    target = args.root / "validation.json"
    write_json(target, result)
    for key, values in result.items():
        print(f"{key}: {values}")
    print("Результаты проверки:", target.resolve())
