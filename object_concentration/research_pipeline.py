"""Повторяемый анализ без доступа к реестру участников и их группам."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .exercise_analysis import analyze
from .exercise_eyes import annotate_gaze
from .exercise_report import write_report
from .exercise_storage import (_atomic_file, _load_rows, build_timeline, load_display,
                               load_session, save_results, session_lock)
from .research_attention import analyze_attention
from .research_coupling import analyze_coupling
from .research_gaze import analyze_gaze, assess_recording
from .research_motor import analyze_motor
from .research_pursuit import analyze_pursuit
from .research_report import write_trial, write_visit
from .research_spectra import analyze_spectra
from .research_trials import _TRIALS


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def write_json(path, value):
    with _atomic_file(path) as f:
        json.dump(_plain(value), f, ensure_ascii=False, allow_nan=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with _atomic_file(path, "utf-8-sig") as f:
        writer = csv.DictWriter(f, list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})


def load_trial(path):
    meta, physics, controls, gaze, events = load_session(path)
    if meta.get("research_trial") != path.name or path.name not in _TRIALS:
        raise ValueError("Неверный каталог исследовательской пробы")
    trial = dict(name=path.name, meta=meta, physics=physics, controls=controls,
                 gaze=gaze, events=events, display=load_display(path),
                 raw=_load_rows(path / "raw.csv"), stimulus=_load_rows(path / "stimulus.csv"))
    for key, rows in trial.items():
        if isinstance(rows, list):
            rows.sort(key=lambda r: (r["time_ms"], r["block_id"]))
    # Пустое числовое поле у стимула не равно действующему параметру со значением 0.
    trial["stimulus"] = [{k: v for k, v in row.items() if v is not None}
                         for row in trial["stimulus"]]
    annotate_gaze(gaze, physics, meta["geometry"] if physics else {}, meta["analysis"])
    return trial


def _conditions(trial):
    """Одинаковые показатели в A и B. Не объединять ряды через границы блоков."""
    result = {}
    for condition in ("A", "B"):
        ids = {i for i, flag in enumerate(trial["meta"]["order"], 1) if flag == condition}
        rows = {k: [r for r in stream if r["block_id"] in ids]
                for k, stream in trial.items() if isinstance(stream, list)}
        part = dict(trial, **rows)
        ends = [r["time_ms"] for r in rows["events"] if r["event"] == "block_end"]
        if len(ends) != len(ids):
            continue
        part["duration_ms"] = len(ids) * trial["meta"]["block_seconds"] * 1000
        visual = analyze_attention(part)["metrics"]
        hands = analyze_motor(part)["metrics"]
        speeds = [g["gaze_speed_px_s"] for g in rows["gaze"] if g.get("gaze_speed_px_s") is not None]
        result[condition] = dict(visual_pct=visual["visual_pct"], rating=visual["rating"],
                                 left_active_ms=hands["left_active_ms"], right_active_ms=hands["right_active_ms"],
                                 mean_gaze_speed_px_s=sum(speeds) / len(speeds) if speeds else None)
    return result


def calculate(trial, background=None):
    """Ни API, ни расчёты не требуют клинических полей."""
    name, meta = trial["name"], trial["meta"]
    if background:
        equipment = dict(meta["equipment"], background=background)
        trial = dict(trial, meta=dict(meta, equipment=equipment))
    times = [rows[-1]["time_ms"] for rows in trial.values() if isinstance(rows, list) and rows]
    motor = analyze_motor(trial)
    if name.startswith("fixation_"):
        eyes = analyze_gaze(trial)
    else:
        # Разброс траектории при движении цели нельзя выдавать за нестабильность фиксации.
        eyes = assess_recording(trial["gaze"], meta)
        eyes["metrics"] = {"valid_pct": eyes["quality"]["valid_pct"]}
        eyes["events"] = []
        eyes["series"] = []
        eyes["notes"] = ["Показатели удержания точки рассчитываются только в пробах фиксации."]
    attention = {} if name in ("rest", "equipment", "posture") else analyze_attention(trial)
    pursuit = analyze_pursuit(trial) if name in ("pursuit", "carriage") else {}
    spectra = analyze_spectra(trial, motor) if name != "rest" else {}
    legacy, scores = {}, []
    if name == "carriage" and trial["physics"]:
        legacy, scores = analyze(meta, trial["physics"], trial["controls"], trial["gaze"], trial["events"])
    coupling = analyze_coupling(trial, motor, spectra) if name in (
        "carriage", "pursuit", "voluntary_movements", "fixation_before", "fixation_after") else {}
    result = dict(name=name, duration_ms=max(times, default=0), motor=motor, eyes=eyes,
                  attention=attention, pursuit=pursuit, spectra=spectra, legacy=legacy,
                  coupling=coupling, scores=scores)
    if legacy and legacy["comparison"]["comparable"]:
        result["conditions"] = _conditions(trial)
    return _plain(result), scores


def features_for(result):
    """Имена фиксированы до подключения групп. Нулевой результат не равен пропуску."""
    name = result["name"]
    values = {}
    for module in ("motor", "eyes", "attention", "pursuit", "spectra", "coupling"):
        for key, value in result[module].get("metrics", {}).items():
            if value is None or type(value) in (float, int):
                values[f"{name}.{module}.{key}"] = value
    legacy = result["legacy"]
    for condition, measurements in result.get("conditions", {}).items():
        for key, value in measurements.items():
            values[f"carriage.{condition}.{key}"] = value
    if legacy:
        for key in ("inside_pct", "rmse", "exits", "mean_return_ms", "max_hold_ms"):
            values[f"carriage.legacy.{key}"] = legacy[key]
        cmp = legacy["comparison"]
        if cmp["comparable"]:
            for condition in ("A", "B"):
                values[f"carriage.inside_{condition}_pct"] = cmp[condition]["inside_pct"]
            values["carriage.delta_pp"] = cmp["differences"]["inside_pct"]
    return values


def _curves(result):
    """Только обзорные кривые для HTML; все вычисления идут по полному ряду."""
    curves = {}
    for module, keys in (("pursuit", ("error_px", "gaze_x", "gaze_y", "target_x", "target_y")),
                         ("eyes", ("dx_px", "dy_px")), ("attention", ("visual_pct",)),
                         ("motor", ("left_magnitude", "right_magnitude"))):
        rows = result[module].get("series", [])
        for key in keys:
            points = []
            previous = None
            for i, row in enumerate(rows):
                current = (row.get("block_id"), row.get("segment"))
                t = row["time_ms"]
                if previous and (current != previous[0] or t - previous[1] > 150):
                    if points and points[-1][1] is not None:
                        points.append([t / 1000, None])
                previous = current, t
                if row.get(key) is None:
                    if points and points[-1][1] is not None:
                        points.append([t / 1000, None])
                elif i % max(1, math.ceil(len(rows) / 500)) == 0:
                    points.append([round(t / 1000, 4), round(row[key], 5)])
            if points:
                curves[key] = points
    for channel, info in result["spectra"].get("signals", {}).items():
        if info.get("power") and info.get("frequency_hz"):
            curves["psd:" + channel] = list(zip(info["frequency_hz"], info["power"]))
    return curves


def _publish_trial(path, trial, result, scores, video_fps):
    meta = trial["meta"]
    timeline = build_timeline(trial["physics"], trial["controls"], trial["gaze"], trial["events"], scores)
    for stream in ("stimulus", "raw"):
        timeline.extend(dict(row, source=stream) for row in trial[stream])
    timeline.sort(key=lambda r: (r["time_ms"], r["block_id"]))
    save_results(path, timeline, result)
    if not result["legacy"]:
        write_trial(path, trial, result)
        return
    replay = None
    if video_fps:
        from .exercise_video import export_videos
        replay = export_videos(path, meta, trial["physics"], timeline, video_fps)
    write_report(path, meta, timeline, dict(result["legacy"], research=result), replay=replay)


def analyze_visit(path: Path, video_fps=30):
    path = path.resolve()
    if not (path / "metadata.json").is_file() or not (path / "trials").is_dir():
        raise ValueError("Укажите каталог визита с metadata.json и trials/")
    with session_lock(path):
        meta = read_json(path / "metadata.json")
        results, features, background, curves = [], {}, {}, {}
        for name in _TRIALS:
            folder = path / "trials" / name
            if not (folder / "metadata.json").is_file():
                continue
            with session_lock(folder):
                trial = load_trial(folder)
                if trial["meta"]["synthetic"] != meta["synthetic"]:
                    raise ValueError("Источник пробы не совпадает с типом визита")
                result, scores = calculate(trial, background)
                if name == "equipment":
                    background = {k: v for k, v in result["spectra"].get("signals", {}).items()
                                  if v["role"] == "raw"}
                _publish_trial(folder, trial, result, scores, video_fps)
                results.append(result)
                if trial["meta"]["status"] == "completed":
                    features.update(features_for(result))
                    curves[name] = _curves(result)
        if not results:
            raise ValueError("В визите нет сохранённых проб")
        write_visit(path, dict(meta, participant_id=path.parent.name, visit_id=path.name), results)
        write_json(path / "curves.json", curves)
        from .research_pdf import write_pdf
        write_pdf(path, meta, results)
        output = dict(features=features, trials=[r["name"] for r in results],
                      synthetic=meta["synthetic"], status=meta["status"], input=meta["input"],
                      tracker=meta["tracker"], order=meta["order"], protocol_version=meta["protocol_version"])
        write_json(path / "metrics.json", output)
        return output
