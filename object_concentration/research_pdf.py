"""PDF из графиков прохождения. Таблицы показателей не подменяют ряды."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _series(rows, key):
    xs, ys = [], []
    previous = None
    for row in rows:
        time = row.get("time_ms")
        value = row.get(key)
        if time is None:
            continue
        if previous is not None and (row.get("block_id") != previous[0]
                                     or time - previous[1] > 150):
            xs.append(time / 1000)
            ys.append(float("nan"))
        xs.append(time / 1000)
        ys.append(float("nan") if value is None else float(value))
        previous = row.get("block_id"), time
    return xs, ys


def _empty(ax, title, text):
    ax.set_title(title)
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def write_pdf(path, meta, results):
    """Пишет report.pdf визита. Нет данных — страница с причиной, не нули."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    target = path / "report.pdf"
    plt.rcParams["font.family"] = "Segoe UI"
    tmp = NamedTemporaryFile(dir=path, suffix=".pdf", delete=False)
    tmp.close()
    by_name = {row["name"]: row for row in results}
    carriage = by_name.get("carriage") or {}
    pursuit = by_name.get("pursuit") or {}
    fixation = by_name.get("fixation_before") or {}
    attention = carriage.get("attention") or {}
    coupling = carriage.get("coupling") or {}
    notes = [
        "Демонстрационные данные." if meta.get("synthetic") else "Запись визита.",
        "Графики описывают измерения, не диагноз.",
        "Остаточная активность рук не называется тремором.",
        "Гипотеза о более медленном или рывковом взгляде проверяется сравнением групп,",
        "а не автоматическим определением болезни по одной записи.",
    ]

    try:
        with PdfPages(tmp.name) as pdf:
            fig, ax = plt.subplots(figsize=(11.0, 7.2))
            ax.axis("off")
            ax.set_title("Отчёт прохождения", loc="left", fontsize=18)
            focus = attention.get("metrics") or {}
            lines = notes + [
                "",
                f"Начало вовлечённости: {_fmt(focus.get('onset_ms'))} мс",
                f"Максимум вовлечённости: {_fmt(focus.get('peak_pct'))} % в {_fmt(focus.get('peak_ms'))} мс",
                f"Средняя скорость взгляда: {_fmt((coupling.get('metrics') or {}).get('mean_gaze_speed_px_s'))} пкс/с",
                f"Задержка реакции взгляда: {_fmt((coupling.get('metrics') or {}).get('gaze_reaction_ms'))} мс",
                f"Доля рывков перевода: {_fmt((coupling.get('metrics') or {}).get('jerky_pct'))} %",
            ]
            ax.text(0.02, 0.92, "\n".join(lines), va="top", fontsize=12)
            pdf.savefig(fig)
            plt.close(fig)

            _time_page(pdf, plt, "Вовлечённость и сосредоточенность",
                       attention.get("series") or [], "visual_pct", "Взгляд в поле, %",
                       marks=[("Начало", focus.get("onset_ms")), ("Максимум", focus.get("peak_ms"))])
            legacy = (carriage.get("legacy") or {})
            scores = carriage.get("scores") or legacy.get("series") or []
            if scores and "concentration_score" in (scores[0] or {}):
                _time_page(pdf, plt, "Прежний индекс сосредоточенности",
                           scores, "concentration_score", "Индекс, 0–100")
            rows = coupling.get("series") or []
            _dual_page(pdf, plt, "Остаточная активность рук и взгляд при управлении",
                       rows, "residual", "Остаток рук", "gaze_speed_px_s", "Скорость взгляда, пкс/с",
                       shade=rows)
            _scatter_page(pdf, plt, "Зависимость остаточной активности и отклонения взгляда",
                          rows, "residual", "gaze_delta_px",
                          "Остаток рук", "Отклонение взгляда от объекта, пкс")
            _spectrum_page(pdf, plt, coupling.get("spectra") or {}, fixation, pursuit)
            _time_page(pdf, plt, "Остановки взгляда",
                       [dict(r, stopped=1.0 if r.get("stopped") else 0.0) for r in rows],
                       "stopped", "Остановка")
            _time_page(pdf, plt, "Скорость перевода взгляда",
                       rows, "gaze_speed_px_s", "пкс/с")
            _time_page(pdf, plt, "Отклонение взгляда от объекта",
                       rows, "gaze_delta_px", "пкс")
            pursuit_rows = (pursuit.get("pursuit") or {}).get("series") or pursuit.get("series") or []
            if pursuit_rows:
                _time_page(pdf, plt, "Ошибка плавного прослеживания",
                           pursuit_rows, "error_px", "пкс")
        os.replace(tmp.name, target)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise
    return target


def _fmt(value):
    if value is None:
        return "нет данных"
    number = float(value)
    if abs(number) >= 100:
        return f"{number:.0f}"
    if abs(number) >= 10:
        return f"{number:.1f}"
    return f"{number:.3g}"


def _time_page(pdf, plt, title, rows, key, ylabel, marks=()):
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    xs, ys = _series(rows, key)
    if not any(y == y for y in ys):
        _empty(ax, title, "Недостаточно данных для графика")
    else:
        ax.plot(xs, ys, lw=1.2)
        for label, time in marks:
            if time is not None:
                ax.axvline(time / 1000, ls="--", lw=1, label=label)
        if marks:
            ax.legend()
        ax.set_xlabel("Время, с")
        ax.set_ylabel(ylabel)
        if key == "visual_pct":
            ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _shade_control(ax, rows):
    start = previous = None
    shaded = False
    for row in rows:
        time = row.get("time_ms")
        if time is None:
            continue
        active = bool(row.get("controlling"))
        broken = previous is not None and (row.get("block_id") != previous.get("block_id")
                                           or time - previous["time_ms"] > 150)
        if start is not None and (not active or broken):
            ax.axvspan(start / 1000, previous["time_ms"] / 1000, color="#dbeafe", alpha=0.7,
                       label="Управление" if not shaded else None, lw=0)
            shaded = True
            start = None
        if active and start is None:
            start = time
        previous = row
    if start is not None and previous is not None:
        ax.axvspan(start / 1000, previous["time_ms"] / 1000, color="#dbeafe", alpha=0.7,
                   label="Управление" if not shaded else None, lw=0)


def _dual_page(pdf, plt, title, rows, left, left_label, right, right_label, shade=None):
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    x1, y1 = _series(rows, left)
    x2, y2 = _series(rows, right)
    if not any(y == y for y in y1 + y2):
        _empty(ax, title, "Недостаточно данных для графика")
    else:
        if shade:
            _shade_control(ax, shade)
        ax.plot(x1, y1, label=left_label, lw=1.2)
        other = ax.twinx()
        other.plot(x2, y2, color="#b45309", label=right_label, lw=1.1)
        ax.set_xlabel("Время, с")
        ax.set_ylabel(left_label)
        other.set_ylabel(right_label)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        extra = other.get_legend_handles_labels()
        ax.legend(handles + extra[0], labels + extra[1], loc="upper right")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _scatter_page(pdf, plt, title, rows, xkey, ykey, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    xs = [r[xkey] for r in rows if r.get(xkey) is not None and r.get(ykey) is not None]
    ys = [r[ykey] for r in rows if r.get(xkey) is not None and r.get(ykey) is not None]
    if len(xs) < 3:
        _empty(ax, title, "Недостаточно совместных измерений")
    else:
        ax.scatter(xs, ys, s=8, alpha=0.45)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _norm(values):
    peak = max((v for v in values if v == v), default=0) or 1
    return [v / peak for v in values]


def _spectrum_page(pdf, plt, coupling, fixation, pursuit):
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.4), sharex=False)
    drawn = False
    for key, label in (("gaze_x", "Взгляд X"), ("left_residual", "Остаток левой руки"),
                       ("right_residual", "Остаток правой руки"),
                       ("left_raw_x", "Стик левой руки")):
        signal = coupling.get(key) or {}
        freq, power = signal.get("frequency_hz") or [], signal.get("power") or []
        if freq and power and len(freq) == len(power):
            axes[0].plot(freq, _norm(power), label=label, lw=1.2)
            drawn = True
    if drawn:
        axes[0].set_title("Спектры взгляда и остаточной активности, нормированные")
        axes[0].set_xlabel("Частота, Гц")
        axes[0].set_ylabel("Доля от максимума")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    else:
        _empty(axes[0], "Спектры взгляда и остаточной активности",
               "Недостаточно непрерывных измерений")

    gaze_drawn = False
    hand_drawn = False
    hand_axis = axes[1].twinx()
    for key, label, color in (("gaze_x", "Взгляд X", "#1d4ed8"),
                              ("left_residual", "Остаток левой руки", "#b45309"),
                              ("right_residual", "Остаток правой руки", "#15803d")):
        signal = coupling.get(key) or {}
        fft = signal.get("fft") or {}
        freq, amp = fft.get("frequency_hz") or [], fft.get("amplitude") or []
        if freq and amp and len(freq) == len(amp):
            if key == "gaze_x":
                axes[1].plot(freq, amp, label=label, color=color, lw=1.2)
                gaze_drawn = True
            else:
                hand_axis.plot(freq, amp, label=label, color=color, lw=1.2)
                hand_drawn = True
    if gaze_drawn or hand_drawn:
        axes[1].set_title("Амплитуда взгляда и остаточной активности по частоте")
        axes[1].set_xlabel("Частота, Гц")
        axes[1].set_ylabel("Амплитуда взгляда, пкс")
        hand_axis.set_ylabel("Амплитуда остатка рук")
        handles, labels = axes[1].get_legend_handles_labels()
        extra = hand_axis.get_legend_handles_labels()
        axes[1].legend(handles + extra[0], labels + extra[1])
        axes[1].grid(True, alpha=0.3)
    else:
        hand_axis.remove()
        _empty(axes[1], "Амплитуда по частоте", "Недостаточно непрерывных измерений")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    del fixation, pursuit
