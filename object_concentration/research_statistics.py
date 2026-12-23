"""Сравнения по участникам: визиты вложены в участника, устройства разделены.

Вход compare — строки визитов по RESEARCH_CONTRACT.md. Внутри каждого
устройства вес участника в групповом анализе равен единице. Для парных
разностей и корреляций сначала отбираются совместно измеренные визиты.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import isfinite, sqrt
from statistics import fmean, stdev
import warnings

import numpy as np
from scipy import stats


_A = "carriage.inside_A_pct"
_B = "carriage.inside_B_pct"
_DELTA = "carriage.delta_pp"
_PRIMARY = (_B, "pd", "et")
_PAIRS = (
    (_A, _B, _DELTA),
    ("fixation_after.eyes.rms_px", "fixation_before.eyes.rms_px", "fixation.change_rms_px"),
)
# Разные источники измерений; составной индекс legacy не используется.
_CORRELATIONS = (
    ("attention.attention.count_error", "attention.attention.visual_pct"),
    ("attention.attention.count_error", _B),
    ("carriage.attention.visual_pct", _B),
    ("pursuit.pursuit.rmse_px", _B),
    ("fixation_before.eyes.rms_px", _B),
    ("carriage.attention.visual_pct", "carriage.legacy.rmse"),
    ("carriage.attention.visual_pct", "fixation_before.eyes.rms_px"),
    ("carriage.attention.visual_pct", "pursuit.pursuit.rmse_px"),
    ("carriage.attention.visual_pct", "pursuit.pursuit.break_count"),
    ("carriage.attention.visual_pct", _DELTA),
) + tuple(
    ("carriage.attention.visual_pct", f"carriage.motor.{hand}_{metric}")
    for hand in ("left", "right")
    for metric in ("goal_mean", "residual_mean", "reaction_ms")
) + tuple(
    ("fixation_before.eyes.rms_px", f"carriage.motor.{hand}_residual_mean")
    for hand in ("left", "right")
) + (
    ("carriage.coupling.mean_gaze_speed_px_s", "carriage.attention.visual_pct"),
    ("carriage.coupling.gaze_reaction_ms", "carriage.attention.visual_pct"),
    ("carriage.coupling.jerky_pct", "pursuit.pursuit.rmse_px"),
    ("carriage.coupling.residual_delta_corr", "carriage.attention.visual_pct"),
    ("pursuit.pursuit.mean_gaze_speed_px_s", "pursuit.pursuit.lag_ms"),
)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _partition(records):
    devices = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    labels, seen = {}, set()
    synthetic = None
    for record in records:
        demo = record.get("synthetic")
        if type(demo) is not bool or record.get("profile", {}).get("synthetic", demo) != demo:
            raise ValueError("Неоднозначный источник данных: требуется synthetic.")
        if synthetic is not None and synthetic != demo:
            raise ValueError("Нельзя смешивать реальные и синтетические наблюдения.")
        synthetic = demo
        device = record.get("input") or "unknown"
        pid, group = record["participant_id"], record["group"]
        key = device, pid, record["visit_id"]
        if key in seen:
            raise ValueError("Повтор записи одного визита для одного устройства.")
        seen.add(key)
        if labels.setdefault(pid, group) != group:
            raise ValueError("Один участник указан в разных группах.")
        values = {k: float(v) if _finite(v) else None for k, v in record["features"].items()}
        for a, b, delta in _PAIRS:
            if values.get(a) is not None and values.get(b) is not None:
                values[delta] = values[a] - values[b]
            elif delta in values and (a in values or b in values):
                values[delta] = None
        devices[device][group][pid].append(values)
    return devices, synthetic


@lru_cache(maxsize=256)
def _critical(df):
    return float(stats.t.ppf(.975, df))


def _interval(mean, se, df):
    margin = _critical(df) * se
    return mean - margin, mean + margin


def _summary(values):
    n = len(values)
    mean = fmean(values) if n else None
    sd = stdev(values) if n >= 2 else None
    low, high = _interval(mean, sd / sqrt(n), n - 1) if sd else (None, None)
    q1, median, q3 = np.percentile(values, [25, 50, 75]).tolist() if n else (None,) * 3
    return dict(n=n, mean=mean, median=median, sd=sd, q1=q1, q3=q3,
                iqr=q3 - q1 if n else None, ci_low=low, ci_high=high)


def _contrast(a, b):
    """Двусторонний Welch и g Хеджеса с приближённой маловыборочной поправкой."""
    n, m = a["n"], b["n"]
    delta = a["mean"] - b["mean"] if n and m else None
    result = dict(n_a=n, n_b=m, difference=delta, effect=None, effect_type="hedges_g",
                  p=None, p_adjusted=None, ci_low=None, ci_high=None)
    if min(n, m) < 2:
        return result
    va, vb = a["sd"] ** 2, b["sd"] ** 2
    x, y = va / n, vb / m
    if not x + y:
        return result
    df = (x + y) ** 2 / (x ** 2 / (n - 1) + y ** 2 / (m - 1))
    se = sqrt(x + y)
    pooled = sqrt(((n - 1) * va + (m - 1) * vb) / (n + m - 2))
    result["effect"] = (1 - 3 / (4 * (n + m - 2) - 1)) * delta / pooled
    result["ci_low"], result["ci_high"] = _interval(delta, se, df)
    result["p"] = float(2 * stats.t.sf(abs(delta) / se, df))
    return result


def _joint(visits, a, b):
    return [(v[a], v[b]) for v in visits if v.get(a) is not None and v.get(b) is not None]


def _paired(pairs):
    """Одна пара средних по совпадающим визитам у каждого участника."""
    result = _summary([a - b for a, b in pairs])
    result.update(difference=result["mean"], effect=None, effect_type="cohen_dz",
                  p=None, p_adjusted=None)
    if result["sd"]:
        n = result["n"]
        result["effect"] = result["mean"] / result["sd"]
        result["p"] = float(2 * stats.t.sf(abs(result["effect"]) * sqrt(n), n - 1))
    return result


def _repeatability(repeated):
    """Однофакторная случайная модель ICC(1,1), в т. ч. при разном числе визитов."""
    k = len(repeated)
    n = sum(map(len, repeated))
    result = dict(n=k, visits=n, within_sd=None, repeatability_limit=None, icc=None)
    if k < 3:
        return result
    grand = fmean(v for values in repeated for v in values)
    within = between = 0.
    for values in repeated:
        mean = fmean(values)
        within += sum((v - mean) ** 2 for v in values)
        between += len(values) * (mean - grand) ** 2
    msw, msb = within / (n - k), between / (k - 1)
    size = (n - sum(len(x) ** 2 for x in repeated) / n) / (k - 1)
    result.update(within_sd=sqrt(msw), repeatability_limit=1.96 * sqrt(2 * msw))
    if msw or msb:
        result["icc"] = (msb - msw) / (msb + (size - 1) * msw)
    return result


def _correlations(pairs, **fields):
    """Пирсон с ДИ Фишера, Спирмен с перестановками рангов (с учётом связок)."""
    n = len(pairs)
    for method in ("pearson", "spearman"):
        row = dict(fields, method=method, n=n, r=None, p=None, p_adjusted=None,
                   ci_low=None, ci_high=None)
        if n >= 5:
            x, y = np.asarray(pairs).T
            if np.ptp(x) and np.ptp(y):
                if method == "pearson":
                    test = stats.pearsonr(x, y)
                    low, high = test.confidence_interval()
                    row.update(r=float(test.statistic), p=float(test.pvalue),
                               ci_low=float(low), ci_high=float(high))
                else:
                    x, y = stats.rankdata(x), stats.rankdata(y)
                    x, y = x - x.mean(), y - y.mean()
                    observed = abs(x @ y)
                    rng = np.random.default_rng(0)
                    hits = 0
                    for _ in range(100):
                        draws = rng.permuted(np.broadcast_to(x, (100, n)), axis=1)
                        hits += int(np.count_nonzero(abs(draws @ y) >= observed))
                    rho = (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
                    row.update(r=float(np.clip(rho, -1, 1)),
                               p=(hits + 1) / 10001)
        yield row


def _holm(rows):
    ranked = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    floor = 0.
    for index, row in enumerate(ranked):
        floor = min(1., max(floor, row["p"] * (len(ranked) - index)))
        row["p_adjusted"] = floor


def _model(device, paired):
    """Смешанная модель на парных средних; нет псевдорепликации визитов."""
    groups = sorted(paired)
    n = sum(map(len, paired.values()))
    result = dict(input=device, n=n, coefficients=[], status="Недостаточно полных пар.")
    if len(groups) < 2 or min(map(len, paired.values())) < 5:
        return result
    try:
        from statsmodels.regression.mixed_linear_model import MixedLM
    except ImportError:
        result["status"] = "Для модели необходим statsmodels."
        return result
    rows, values = [], []
    for group in groups:
        dummy = [int(group == other) for other in groups[1:]]
        for a, b in paired[group]:
            rows.extend([[1, 0, *dummy, *([0] * len(dummy))], [1, 1, *dummy, *dummy]])
            values.extend([b, a])
    names = ["intercept", "A-B", *groups[1:], *(f"(A-B):{g}" for g in groups[1:])]
    result.update(reference=groups[0], status="Неустойчивая модель; оценки не выводятся.")
    if all(len({a - b for a, b in pairs}) == 1 for pairs in paired.values()):
        return result
    try:
        with warnings.catch_warnings(record=True) as issues:
            warnings.simplefilter("always")
            fit = MixedLM(values, np.asarray(rows), np.repeat(np.arange(n), 2)).fit()
            estimates = fit.fe_params
            errors = fit.bse_fe
            if (issues or not fit.converged or not np.isfinite(estimates).all()
                    or not np.isfinite(errors).all() or min(errors) <= 0):
                return result
    except (ValueError, np.linalg.LinAlgError, ArithmeticError):
        return result
    for term, estimate, se in zip(names, estimates.tolist(), errors.tolist()):
        result["coefficients"].append(dict(term=term, estimate=estimate,
                                           ci_low=estimate - 1.96 * se, ci_high=estimate + 1.96 * se,
                                           p=float(2 * stats.norm.sf(abs(estimate / se))),
                                           p_adjusted=None))
    result["status"] = "ok"
    return result


def _group(result, device, group, people, metrics):
    fields = dict(input=device, group=group)
    summaries = {}
    for metric in metrics:
        means, repeated = [], []
        for pid, visits in people.items():
            values = [v[metric] for v in visits if v.get(metric) is not None]
            if values:
                means.append(fmean(values))
            if len(values) >= 2:
                repeated.append(values)
            if len(visits) >= 2:
                result["within"].append(dict(fields, participant_id=pid, metric=metric,
                                             visits=len(visits), **_summary(values)))
        row = dict(fields, metric=metric, participants=len(people), **_summary(means))
        result["summary"].append(row)
        summaries[metric] = row
        if repeated:
            result["repeatability"].append(dict(fields, metric=metric, **_repeatability(repeated)))

    conditions = []
    for a, b, delta in _PAIRS:
        if a not in metrics or b not in metrics:
            continue
        pairs = []
        for visits in people.values():
            joint = _joint(visits, a, b)
            if joint:
                pairs.append(tuple(map(fmean, zip(*joint))))
        result["paired"].append(dict(fields, metric=delta, metric_a=a, metric_b=b, **_paired(pairs)))
        if delta == _DELTA:
            conditions = pairs

    for a, b in _CORRELATIONS:
        if a not in metrics or b not in metrics:
            continue
        pair_fields = dict(fields, metric_a=a, metric_b=b)
        pairs = []
        for pid, visits in people.items():
            joint = _joint(visits, a, b)
            if joint:
                pairs.append(tuple(map(fmean, zip(*joint))))
            if len(joint) >= 5:
                result["correlations"].extend(_correlations(
                    joint, **pair_fields, level="within", participant_id=pid))
        result["correlations"].extend(_correlations(pairs, **pair_fields, level="between"))
    return summaries, conditions


def compare(records):
    """Сводки, сравнения, повторяемость и независимые связи на уровне участника."""
    devices, synthetic = _partition(records)
    notes = [
        "Устройства разделены. В группах n — участники; визиты усреднены внутри участника. "
        "Для пар и корреляций нужны обе метрики в одном визите. Пропуски исключены, не нули.",
        "Основной контраст: PD минус ET по удержанию в B (без подсветки), п.п. "
        "Остальные поисковые. Холм отдельно для основных по устройствам и для всех вторичных p.",
        "95% ДИ средних и разностей — t, без поправки. Между группами — Уэлч и g Хеджеса; "
        "парные разности (A с подсветкой минус B, после минус до) — парный t и d_z. "
        "Если n < 2 или стандартная ошибка нулевая, вывод по тесту невозможен.",
        "Повторяемость: ICC(1,1), внутрисубъектное SD и предел 1,96√2·SD у ≥3 участников "
        "с повторными визитами; предполагаются сопоставимые визиты и отсутствие тренда.",
        "Заранее заданные пары разных измерений: ≥5 полных наблюдений с вариацией. "
        "Пирсон (ДИ Фишера), Спирмен (10 000 перестановок). Внутри участника анализ "
        "по визитам поисковый: зависимость от порядка визитов не учтена.",
        "Смешанная модель удержания: условие × группа, случайный интерсепт участника, "
        "парные средние, ≥5 участников на группу, асимптотические ДИ и тесты.",
        "Малые выборки, пропуски и неоднородность условий ограничивают выводы. "
        "Связи не устанавливают причинность и не служат диагностикой.",
    ]
    if not devices:
        notes.append("Нет визитов для сравнения.")
    if synthetic:
        notes.append("Только синтетические данные: результаты демонстрационные.")
    if "unknown" in devices:
        notes.append("Тип ввода не указан: сопоставимость устройств не подтверждена.")
    result = dict(summary=[], contrasts=[], paired=[], within=[], repeatability=[],
                  correlations=[], models=[], notes=notes, synthetic=synthetic)
    for device, groups in sorted(devices.items()):
        metrics = sorted({k for people in groups.values() for visits in people.values()
                          for v in visits for k in v})
        summaries, paired = {}, {}
        for group, people in sorted(groups.items()):
            summaries[group], paired[group] = _group(result, device, group, people, metrics)
        if _A in metrics and _B in metrics:
            result["models"].append(_model(device, paired))
        for metric in metrics:
            for a, b in combinations(sorted(groups), 2):
                if (metric, b, a) == _PRIMARY:
                    a, b = b, a
                test = _contrast(summaries[a][metric], summaries[b][metric])
                result["contrasts"].append(dict(
                    input=device, metric=metric, group_a=a, group_b=b,
                    primary=(metric, a, b) == _PRIMARY, **test))
    result["contrasts"].sort(key=lambda row: not row["primary"])
    primary = [row for row in result["contrasts"] if row["primary"]]
    if len([row for row in primary if row["p"] is not None]) < len(devices):
        notes.append("Не для всех устройств достаточно данных для основного контраста.")
    _holm(primary)
    secondary = [row for row in result["contrasts"] if not row["primary"]]
    secondary.extend(result["paired"])
    secondary.extend(result["correlations"])
    for model in result["models"]:
        secondary.extend(model["coefficients"])
    _holm(secondary)
    return result
