"""Автономные HTML-отчёты. Только измерения; профили не встраиваются в HTML."""

from __future__ import annotations

import json
from pathlib import Path

from .exercise_report import _finite
from .exercise_storage import _atomic_file


_TRIALS = {
    "equipment": "Проверка оборудования",
    "fixation_before": "Фиксация до нагрузки",
    "pursuit": "Зрительное слежение",
    "attention": "Зрительное внимание",
    "rest": "Покой",
    "posture": "Удержание позы",
    "voluntary_movements": "Произвольные движения",
    "carriage": "Удержание объекта",
    "fixation_after": "Фиксация после нагрузки",
}
_MODULES = ("eyes", "motor", "pursuit", "attention", "spectra", "coupling")
_TIME = ("time_ms", "block_id", "segment")
_SERIES = {
    "eyes": ("dx_px", "dy_px"),
    "motor": ("left_goal", "right_goal", "left_residual", "right_residual",
              "left_magnitude", "right_magnitude"),
    "pursuit": ("target_x", "target_y", "gaze_x", "gaze_y", "error_px",
                "target_speed_px_s", "gaze_speed_px_s"),
    "attention": ("visual_pct",),
    "coupling": ("gaze_speed_px_s", "gaze_delta_px", "residual", "stopped"),
}


def _pick(row, keys):
    return {k: row[k] for k in keys if k in row}


def _meta(meta):
    data = _pick(meta, ("synthetic", "status", "input", "tracker", "order", "protocol_version",
                        "participant_id", "visit_id", "width", "height"))
    data["gap"] = meta.get("analysis", {}).get("gaze_gap_ms", 150)
    data["error"] = (meta.get("calibration") or {}).get("median_error_px")
    return data


def _metrics(values):
    return {k: v for k, v in values.items() if v is None or type(v) in (int, float)}


def _research_data(result, *, summary=False):
    """Не дублировать legacy и большие промежуточные массивы анализаторов."""
    data = _pick(result, ("name", "duration_ms", "conditions"))
    for name in _MODULES:
        analysis = result.get(name)
        if not analysis:
            continue
        item = data[name] = {"metrics": _metrics(analysis.get("metrics", {})),
                             "notes": analysis.get("notes", [])}
        if name == "eyes":
            item["quality"] = _metrics(analysis.get("quality", {}))
        if summary:
            continue
        item["events"] = analysis.get("events", [])
        if name == "pursuit":
            item["events"] = item["events"] + analysis.get("tracking_losses", [])
        if name == "attention":
            item["answers"] = analysis.get("answers", [])
        if name == "spectra":
            for field in ("signals", "pairs"):
                item[field] = {
                    key: _pick(value, ("frequency_hz", "power", "spectrogram", "dominant_hz",
                                       "amplitude", "coherence", "lag_ms", "correlation", "notes",
                                       "quality", "block_id", "start_ms", "end_ms"))
                    for key, value in analysis.get(field, {}).items()
                }
        else:
            keys = _TIME + _SERIES[name]
            item["series"] = [_pick(r, keys) for r in analysis.get("series", [])]
    if summary and result.get("legacy"):
        data["legacy"] = {"metrics": _metrics(result["legacy"])}
    return data


def _streams(trial):
    streams = {}
    for name, keys in {
        "controls": ("hand", "x", "y", "input_event"),
        "raw": ("hand", "raw_x", "raw_y"),
        "stimulus": ("kind", "x", "y", "hand", "dx", "dy", "shape"),
        "events": ("event", "detail"),
    }.items():
        streams[name] = [_pick(r, _TIME + keys) for r in trial.get(name, [])]
    gaze = streams["gaze"] = []
    for row in trial.get("gaze", []):
        sample = _pick(row, _TIME)
        if row.get("gaze_valid") and not row.get("blink"):
            sample.update(_pick(row, ("gaze_x", "gaze_y", "filtered_x", "filtered_y",
                                      "gaze_speed_px_s")))
        sample.update(_pick(row, ("head_x", "head_y")))
        gaze.append(sample)
    return streams


def _write(path, title, data, app, *, synthetic=False, body=""):
    from plotly.offline import get_plotlyjs

    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(_finite(dict(data, trials=_TRIALS)), ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    badge = '<span class="demo">Демонстрация · Синтетические данные</span>' if synthetic is True else ""
    with _atomic_file(path) as f:
        f.writelines((
            '<!doctype html>\n<html lang="ru"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            "<title>", title, " · Исследование</title><style>", _STYLE,
            '</style></head><body class="rs"><main><header>', badge,
            "<h1>", title, '</h1><p id="context"></p></header>', body,
            '<div id="content"></div><noscript>Для просмотра отчёта включите JavaScript.</noscript>',
            '</main><script id="data" type="application/json">', payload,
            '</script><script>', get_plotlyjs(), '</script><script>(()=>{"use strict";',
            'const D=JSON.parse(document.getElementById("data").textContent);',
            'document.getElementById("data").remove();', _COMMON_JS, app,
            "})();</script></body></html>",
        ))


def write_trial(path, trial, result):
    """Записать отчёт по одной пробе без плеера в каталог этой пробы."""
    meta = _meta(trial["meta"])
    data = dict(meta=meta, result=_research_data(result), streams=_streams(trial))
    _write(Path(path) / "report.html", _TRIALS[trial["name"]], data,
           _DETAIL_JS, synthetic=meta.get("synthetic"))


def write_visit(path, meta, results):
    """Сводка без копий временных рядов. Ссылки работают и при открытии с диска."""
    summaries = [_research_data(r, summary=True) for r in results]
    links = "".join(f'<a href="trials/{r["name"]}/report.html">{_TRIALS[r["name"]]}</a>'
                    for r in summaries)
    _write(Path(path) / "report.html", "Результаты визита",
           dict(meta=_meta(meta), results=summaries), _VISIT_JS,
           synthetic=meta.get("synthetic"), body=f'<nav aria-label="Отчёты по пробам">{links}</nav>')


def write_comparison(path, records, stats):
    """Раздельное сравнение по типу ввода; источники не должны смешиваться."""
    rows = []
    synthetic = stats.get("synthetic")
    for record in records:
        demo = record["synthetic"]
        profile = record.get("profile", {})
        if (type(demo) is not bool or (synthetic is not None and synthetic is not demo)
                or profile.get("synthetic", demo) is not demo):
            raise ValueError("Синтетические и реальные данные сравниваются раздельно.")
        synthetic = demo
        features = _metrics(record["features"])
        # Те же парные разности по одному визиту, что и в research_statistics.
        for a, b, delta in (
            ("carriage.inside_A_pct", "carriage.inside_B_pct", "carriage.delta_pp"),
            ("fixation_after.eyes.rms_px", "fixation_before.eyes.rms_px", "fixation.change_rms_px"),
        ):
            if a in features or b in features:
                x, y = features.get(a), features.get(b)
                features[delta] = x - y if x is not None and y is not None else None
        row = _pick(record, ("participant_id", "visit_id", "group"))
        # В отчёте нужны только условия для фильтров, не вся анкета и не комментарии.
        for key in ("condition", "conditions", "order", "tracker", "visual_conditions",
                    "vision_correction", "dominant_hand", "gamepad_experience", "fatigue_before"):
            value = record.get(key, profile.get(key))
            if isinstance(value, (str, int, float, bool)) and value != "":
                row[key] = value
        rows.append(dict(row, input=record.get("input") or "unknown", features=features,
                         curves=record.get("curves", {})))
    _write(Path(path) / "comparison.html", "Сравнение групп",
           dict(records=rows, stats=stats, synthetic=synthetic),
           _COMPARISON_JS, synthetic=synthetic)


def _carriage_script():
    """Вызывается внутри плеера с его потоками, без второй копии Plotly."""
    return """
    (()=>{
      const container=add($("comparison").closest("section").parentElement,"div",null,"rs");
      container.id="content";
      $("journal").closest("section").before(container);
      const D={result:m.research,streams,meta:{...meta,gap:meta.analysis?.gaze_gap_ms ?? 150,
        error:meta.calibration?.median_error_px},carriage:true};
      {
    """ + _COMMON_JS + _DETAIL_JS + "}})();"


_STYLE = """
body.rs{margin:0;background:#eff4f6;font:16px/1.5 "Segoe UI",Arial,sans-serif}
.rs{color:#132e40;--muted:#516778;--edge:#d9e4e9;--teal:#007772;font-variant-numeric:tabular-nums}
.rs *{box-sizing:border-box;min-width:0}
.rs main{max-width:1296px;margin:auto;padding:26px clamp(12px,3vw,42px) 54px}
.rs :is(h1,h2,h3,p,figure){margin:0}
.rs h1{font-size:clamp(28px,4vw,44px);line-height:1.18;letter-spacing:-.03em}
.rs h2{font-size:22px;line-height:1.3;letter-spacing:-.02em}
.rs h3{font-size:17px;font-weight:600}
.rs header{background:#123245;color:white;padding:clamp(20px,4vw,42px);border-radius:18px}
.rs header p{margin-top:12px;color:#cfe4ec}
.rs .demo{display:inline-block;background:#ffdfa5;color:#683208;padding:4px 12px;
  border-radius:6px;font-weight:600;margin-bottom:14px}
.rs :is(section,.tiles>div,details){background:white;border:1px solid var(--edge);
  border-radius:14px;padding:clamp(14px,2vw,24px)}
.rs :is(section,.tiles,details,nav,.grid){margin-top:16px}
.rs .tiles,.rs .grid,.rs .filters{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}
.rs .tiles,.rs .filters{grid-template-columns:repeat(auto-fit,minmax(min(210px,100%),1fr))}
.rs .tiles strong{display:block;font-size:clamp(20px,2.3vw,30px);font-weight:600;overflow-wrap:anywhere}
.rs .grid section{margin:0}
.rs small,.rs .sub,.rs label{font-size:14px;color:var(--muted)}
.rs .sub{margin-top:6px}
.rs .warn{margin-top:12px;background:#fff4dc;color:#733a06;border-left:4px solid #db8a27;
  padding:10px 14px;border-radius:6px;font-size:15px}
.rs .row,.rs nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.rs .row{justify-content:space-between}
.rs :is(nav a,button,select){font:inherit;font-size:14px;text-decoration:none;padding:9px 12px;
  border:1px solid #b9ccd4;border-radius:8px;cursor:pointer;max-width:100%;color:#145956;background:white}
.rs select{width:100%;display:block;margin-top:4px;color:#132e40;text-overflow:ellipsis}
.rs button{font-weight:600}
.rs button[aria-pressed=true]{background:#007772;color:white;border-color:#007772}
.rs :is(a,button,select):hover:not(:disabled){border-color:var(--teal);background:#e5f6f4}
.rs button[aria-pressed=true]:hover:not(:disabled){background:#005c59}
.rs button:disabled{opacity:.5;cursor:default}
.rs :focus-visible{outline:3px solid #267aa9;outline-offset:2px}
.rs summary{cursor:pointer;font-weight:600;font-size:17px;overflow-wrap:anywhere}
.rs .scroll{overflow:auto;max-height:430px;margin-top:12px}
.rs table{border-collapse:collapse;width:100%;font-size:14px;text-align:right}
.rs :is(th,td){padding:9px 10px;border-bottom:1px solid var(--edge);white-space:nowrap}
.rs th{position:sticky;top:0;background:#f3f7f9;font-weight:600;z-index:1}
.rs :is(th,td):first-child{text-align:left}
.rs td:first-child,.rs .events td:last-child{overflow-wrap:anywhere;white-space:normal;min-width:130px}
.rs tbody tr:hover{background:#f6fbfc}
.rs .plot-area{height:315px;margin-top:10px}
.rs header p,.rs header .sub{overflow-wrap:anywhere;color:#d4e9f1}
.rs .empty{padding:18px;margin-top:12px;border-radius:8px;background:#f3f7f9;color:var(--muted)}
.rs .filters,.rs .actions{margin-top:14px}
.rs [hidden]{display:none!important}
@media(max-width:840px){.rs .grid{grid-template-columns:1fr}.rs .plot-area{height:290px}}
@media(max-width:560px){.rs main{padding-top:12px}.rs .tiles{grid-template-columns:1fr 1fr;gap:8px}
  .rs h2{font-size:19px}.rs .tiles>div{padding:12px}.rs .filters{gap:9px;grid-template-columns:1fr 1fr}}
"""

_COMMON_JS = r"""
const $=id=>document.getElementById(id), root=$("content"), num=Number.isFinite;
const fmt=v=>num(v)?v.toLocaleString("ru-RU",{maximumSignificantDigits:5}):"—";
const sec=v=>num(v)?fmt(v/1000)+" с":"—";
const palette=["#007772","#3859b0","#b45309","#874aa0","#b83c5e","#496779"];
const modules={eyes:"Взгляд",motor:"Движения рук",pursuit:"Слежение",attention:"Внимание",
  spectra:"Спектральный анализ",legacy:"Удержание"};
const words={keyboard:"Клавиатура",joystick:"Джойстик",none:"Без трекера",external:"Внешний трекер",
  unknown:"Не указано",control:"Контроль",motor:"Двигательная группа",pd:"PD",et:"ET",
  mediapipe:"MediaPipe",synthetic:"Моделирование",completed:"Завершено",aborted:"Прервано",
  recording:"Запись не завершена",left:"Левая",right:"Правая",both:"Обе руки"};
const terms={valid_pct:"Валидные отсчёты, %",rms_px:"Разброс RMS, пкс",mad_x_px:"MAD по X, пкс",
  mad_y_px:"MAD по Y, пкс",bcea_px2:"Площадь эллипса BCEA, пкс²",mae_px:"Абсолютная ошибка, пкс",
  rmse_px:"Ошибка RMSE, пкс",lag_ms:"Запаздывание, мс",gain:"Коэффициент усиления",
  visual_pct:"Взгляд в поле, %",onset_ms:"Начало, мс",peak_ms:"Пик, мс",count_error:"Ошибка счёта",
  rating:"Самооценка, 0–10",correct_pct:"Точных ответов, %",error_range:"Размах ошибок счёта",
  coverage_pct:"Пригодное время, %",sustained_ms:"Устойчивые периоды, мс",mean_return_ms:"Средний возврат, мс",
  dx_px:"Отклонение X, пкс",dy_px:"Отклонение Y, пкс",error_px:"Ошибка, пкс",magnitude:"Модуль команды",
  target_x:"Цель X",target_y:"Цель Y",sd_x_px:"СКО X, пкс",sd_y_px:"СКО Y, пкс",
  candidate_count:"Кандидаты событий",fixation_count:"Фрагменты фиксации",rms_s2s_px:"RMS соседей, пкс",
  dispersion_px:"Разброс, пкс",head_shift:"Сдвиг головы, доля кадра",exit_count:"Выходы",
  recovery_count:"Возвраты",recovery_ms:"Восстановление, мс",tracking_loss_count:"Потери трекинга",
  tracking_loss_ms:"Потери трекинга, мс",break_count:"Срывы слежения",mean_break_ms:"Средний срыв, мс",
  mean_activation_ms:"Средняя активация, мс",max_magnitude:"Пиковый модуль",mean_magnitude:"Средний модуль",
  simultaneous_ms:"Одновременное управление, мс",cancellation_ms:"Противодействие рук, мс",
  turns:"Изменения направления",mean_speed:"Средняя скорость, ед./с",max_speed:"Макс. скорость, ед./с",
  mean_acceleration:"Среднее ускорение, ед./с²",max_acceleration:"Макс. ускорение, ед./с²",
  path_length:"Длина пути",smoothness:"Плавность",responses:"Ответы",stimuli:"Стимулы",
  rmse:"RMSE, пкс",exits:"Выходы",max_hold_ms:"Максимальное удержание, мс",
  A:"С подсветкой",B:"Без подсветки",mean_x:"Среднее X",mean_y:"Среднее Y",std:"СКО",rms:"RMS",
  inside_pct:"Удержание, %",inside_A_pct:"С подсветкой, %",inside_B_pct:"Без подсветки, %",
  delta_pp:"Разность A − B, п. п.",mean_score:"Средний индекс",duration_ms:"Длительность, мс",
  change_rms_px:"Разность после − до, пкс",rate_hz:"Частота регистрации, Гц",
  noise_step_px:"Шум соседних точек, пкс",repeat_shift_px:"Повторное смещение, пкс",
  mean_error_px:"Средняя ошибка, пкс",path_px:"Путь, пкс",drift_px:"Дрейф, пкс",
  hand:"Рука",end_ms:"Конец, мс",stabilization_ms:"Стабилизация, мс",overshoot_deg:"Перелёт, °",
  overshoot_px:"Перелёт, пкс",other_active_ms:"Вторая рука, мс",return_ms:"Возврат, мс",
  usable_ms:"Пригодное время, мс",inside_ms:"В поле, мс",outside_ms:"Вне поля, мс",
  distractions:"Выходы из поля",periods:"Периоды",decline_ms:"Снижение, мс",peak_pct:"Пик, %",
  mean_target_speed_px_s:"Средняя скорость цели, пкс/с",max_target_speed_px_s:"Пик скорости цели, пкс/с",
  max_gaze_speed_px_s:"Пик скорости взгляда, пкс/с",correlation:"Корреляция",
  activations:"Активации",raw_events:"Исходные события",goal_mean:"Средняя проекция",
  residual_mean:"Средний остаток",compensation_mean:"Средняя компенсация",
  gaze_x:"Взгляд X",gaze_y:"Взгляд Y",head_x:"Голова X",head_y:"Голова Y",
  eye_x:"Радужка X",eye_y:"Радужка Y",raw_x:"Исходная ось X",raw_y:"Исходная ось Y",
  object_x:"Объект X",object_y:"Объект Y",disturbance_x:"Возмущение X",disturbance_y:"Возмущение Y",
  stimulus_x:"Стимул X",stimulus_y:"Стимул Y",residual:"Остаток",
  active_ms:"Активность, мс",effort_ms:"Усилие, мс",share_pct:"Доля, %",reaction_ms:"Реакция, мс",
  gaze_hz:"Частота взгляда, Гц",fixations:"Фиксации",gaze_gaps:"Пропуски взгляда",
  mean_fixation_ms:"Средняя фиксация, мс",mean_gaze_speed_px_s:"Средняя скорость взгляда, пкс/с"};
function term(key){
  if(terms[key])return terms[key];
  const block=key.match(/^block_(\d+)_(.+)$/);
  if(block)return "Блок "+block[1]+" · "+term(block[2]);
  const statistic=key.match(/^(.+)_(dominant_hz|independent_hz|amplitude|width_hz|snr_db|entropy|stability|rms|std|joint_coherence|joint_phase_rad|lag_ms|correlation)$/);
  if(statistic){
    const names={dominant_hz:"Основная частота, Гц",independent_hz:"Без совпадения с эталоном, Гц",
      amplitude:"Амплитуда",width_hz:"Ширина, Гц",snr_db:"Сигнал/шум, дБ",entropy:"Энтропия",
      stability:"Устойчивость",joint_coherence:"Когерентность",joint_phase_rad:"Фаза, рад"};
    const signals=statistic[1].match(/^(.*?)(?=_(?:right_raw|left_raw|gaze_[xy]|object_[xy]|head_[xy]|left_residual|right_residual|right_eye))/);
    const channel=signals?term(signals[1])+" × "+term(statistic[1].slice(signals[1].length+1)):term(statistic[1]);
    return channel+" · "+(names[statistic[2]]??terms[statistic[2]]);
  }
  if(key.startsWith("raw_"))return "До обработки · "+term(key.slice(4));
  if(/^[xy]_/.test(key))return key[0].toUpperCase()+" · "+term(key.slice(2));
  const hand=key.match(/^(left|right)_(.*)/);
  return hand?words[hand[1]]+" · "+term(hand[2]):terms[key]??key;
}
function el(parent,tag,text,cls){
  const n=document.createElement(tag);
  if(text!=null)n.textContent=text;
  if(cls)n.className=cls;
  parent.append(n);
  return n;
}
function context(meta){
  $("context").textContent=[meta.status,meta.input,meta.tracker,meta.order&&"Порядок: "+meta.order]
    .filter(Boolean).map(x=>words[x]??x).join(" · ");
}
const note=(p,text)=>el(p,"p",text,"sub");
const empty=(p,text="Нет данных")=>el(p,"p",text,"empty");
function section(parent,title,subtitle){
  const box=el(parent,"section");
  el(box,"h2",title);
  if(subtitle)note(box,subtitle);
  return box;
}
function tile(p,title,value){
  const box=el(p,"div");
  el(box,"small",title);el(box,"strong",value);
}
function table(p,head,rows,cls){
  if(!rows.length)return empty(p);
  const t=el(el(p,"div",null,"scroll"),"table",null,cls);
  const tr=el(el(t,"thead"),"tr");
  head.forEach(v=>el(tr,"th",v));
  const body=el(t,"tbody");
  for(const row of rows){
    const line=el(body,"tr");
    for(const v of row)el(line,"td",v??"—");
  }
}
function select(p,label,choices,id){
  const s=el(el(p,"label",label),"select");
  if(id)s.id=id;
  for(const [value,text] of choices)s.add(new Option(text,value));
  return s;
}
function plot(p,data,xLabel="",yLabel="",extra={}){
  const axis={gridcolor:"#e1eaee",zerolinecolor:"#b9c9d1",automargin:true,nticks:6};
  const box=el(p,"div",null,"plot-area");
  Plotly.newPlot(box,data,{margin:{l:45,r:18,t:14,b:44},separators:", ",
    font:{family:"Segoe UI, Arial, sans-serif",size:12,color:"#516778"},colorway:palette,
    legend:{orientation:"h",y:1.03,yanchor:"bottom"},hovermode:"closest",
    ...extra,xaxis:{...axis,title:{text:xLabel},...extra.xaxis},
    yaxis:{...axis,title:{text:yLabel},...extra.yaxis}},
    {responsive:true,displayModeBar:"hover",displaylogo:false,showTips:false,doubleClick:"reset",
      modeBarButtons:[["toImage","resetScale2d"]]});
  return box;
}
function metrics(p,r){
  for(const [k,name] of Object.entries(modules)){
    const rows=Object.entries(r[k]?.metrics??{});
    if(!rows.length)continue;
    const details=el(p,"details");
    el(details,"summary",name+" · "+rows.length);
    table(details,["Показатель","Значение","Код"],rows.map(([k,v])=>[term(k),fmt(v),k]));
  }
}
function notes(p,r){
  const items=new Set(Object.keys(modules).flatMap(k=>r[k]?.notes??[]));
  for(const text of items)note(p,text);
}
"""

_VISIT_JS = r"""
context(D.meta);
const results=D.results;
if(D.meta.participant_id)note($("context").parentNode,`${D.meta.participant_id} · ${D.meta.visit_id} · Протокол ${D.meta.protocol_version} · ${D.meta.width} × ${D.meta.height}`);
const panel=section(root,"Обзор проб","Время без пауз. Взгляд в поле — доля пригодного времени, не оценка мышления. Прочерк — нет оценки.");
table(panel,["Проба","Время","Валидно, %","Взгляд в поле, %","RMSE, пкс","Удержание, %"],
  results.map(r=>[D.trials[r.name],sec(r.duration_ms),fmt(r.eyes?.metrics.valid_pct),
    fmt(r.attention?.metrics.visual_pct),fmt(r.pursuit?.metrics.rmse_px),fmt(r.legacy?.metrics.inside_pct)]));
const timed=results.filter(r=>num(r.duration_ms));
if(timed.length)plot(panel,[{type:"bar",orientation:"h",y:timed.map(r=>D.trials[r.name]),
  x:timed.map(r=>r.duration_ms/1000),hovertemplate:"%{y}: %{x:.2f} с<extra></extra>"}],
  "Активное время, с","",{yaxis:{autorange:"reversed",type:"category"}});
for(const r of results){
  const box=section(root,D.trials[r.name]);
  notes(box,r);metrics(box,r);
}
"""

_DETAIL_JS = r"""
const {meta,result:r,streams:s,carriage}=D;
const gaze=s.gaze, eyes=r.eyes?.metrics??{}, track=r.pursuit?.series??[];
if(!carriage){
  context(meta);
  const tiles=el(root,"div",null,"tiles");
  tile(tiles,"Активное время",sec(r.duration_ms));
  tile(tiles,"Отсчёты взгляда",fmt(gaze.length));
  tile(tiles,"Валидные отсчёты, %",fmt(eyes.valid_pct));
  tile(tiles,"Команды рук",fmt(s.controls.length));
}
const quality=section(root,carriage?"Исследование · качество и ограничения":"Качество и ограничения",
  "Пропуски не равны нулю. Направление команды не раскрывает намерение, а фиксация не доказывает сознательного внимания.");
if(!gaze.length)note(quality,"Нет записей взгляда.");
if(r.conditions?.A&&r.conditions?.B){
  const box=section(root,"Показатели по условию подсветки","Скорость взгляда во время движения объекта не равна нестабильности фиксации.");
  table(box,["Показатель","A · с подсветкой","B · без подсветки","A − B"],Object.keys(r.conditions.A).map(k=>{
    const a=r.conditions.A[k],b=r.conditions.B[k];return [term(k),fmt(a),fmt(b),num(a)&&num(b)?fmt(a-b):"—"];
  }));
}
const answers=r.attention?.answers??[];
if(answers.some(a=>num(a.expected))){
  table(section(root,"Счёт кругов","Помимо внимания проба зависит от зрения и рабочей памяти."),
    ["Блок","Показано","Ответ","Абс. ошибка"],answers.map(a=>[a.block_id,fmt(a.expected),fmt(a.response),fmt(a.count_error)]));
}
if(num(meta.error))note(quality,"Медианная ошибка калибровки: "+fmt(meta.error)+" пкс.");
const q=r.eyes?.quality??{};
if(num(q.valid_samples))table(quality,["Валидно","Пропуски","Макс. пропуск, мс","Моргания, %","Частота, Гц","Шум, пкс"],
  [[q.valid_samples,q.missing_samples,q.longest_missing_ms,q.blink_pct,q.rate_hz,q.noise_step_px].map(fmt)]);
if(!carriage)note(quality,"Активное время без пауз, с. Координаты поля: X вправо, Y вниз. Выделите область для увеличения, дважды нажмите для сброса.");
const limitations=el(quality,"details");
el(limitations,"summary","Ограничения и методика анализа");
notes(limitations,r);
if(limitations.childElementCount===1)limitations.remove();
const grid=el(root,"div",null,"grid");
const pauses=s.events.filter(e=>e.event==="pause"||e.event==="resume").map(e=>e.time_ms);
function cut(a,b,gap){
  return a.block_id!==b.block_id||a.segment!==b.segment||a.time_ms-b.time_ms>gap||
    pauses.some(t=>b.time_ms<t&&t<=a.time_ms);
}
function timeline(title,unit,specs){
  const traces=[];
  for(const [rows,key,name,step=false,gap=Infinity] of specs){
    const x=[],y=[];
    let prev;
    for(const a of rows){
      if(!num(a.time_ms))continue;
      if(prev&&cut(a,prev,gap)){
        x.push(null);y.push(null);
      }
      x.push(a.time_ms/1000);y.push(num(a[key])?a[key]:null);
      prev=a;
    }
    if(!y.some(num))continue;
    const color=palette[traces.length%palette.length];
    const eventsOnly=key==="raw_x"||key==="raw_y";
    traces.push({x,y,name,mode:eventsOnly?"markers":"lines",marker:{color,size:5},
      line:{color,shape:step?"hv":"linear",width:1.8},connectgaps:false,
      hovertemplate:name+": %{y:.3f}<br>%{x:.3f} с<extra></extra>"});
    if(eventsOnly)continue;
    const solo=[];
    y.forEach((v,i)=>{if(num(v)&&!num(y[i-1])&&!num(y[i+1]))solo.push(i)});
    if(solo.length)traces.push({x:solo.map(i=>x[i]),y:solo.map(i=>y[i]),mode:"markers",
      name,showlegend:false,marker:{color}});
  }
  if(!traces.length)return;
  const error=title==="Ошибка слежения";
  const shapes=error?(r.pursuit?.events??[]).filter(e=>num(e.end_ms)&&["tracking_loss","pursuit_break"].includes(e.event))
    .map(e=>({type:"rect",x0:e.time_ms/1000,x1:e.end_ms/1000,yref:"paper",y0:0,y1:1,layer:"below",
      line:{width:0},opacity:.25,fillcolor:e.event==="tracking_loss"?"#718399":"#d97706"})):[];
  plot(section(grid,title,error?"Оранжевый фон — срыв слежения, серый — потеря трекинга.":""),
       traces,"Время, с",unit,{hovermode:"x",showlegend:true,shapes});
}
if(!carriage){
  for(const axis of ["x","y"]){
    timeline("Координата "+axis.toUpperCase()+" · взгляд","пкс",[
      [gaze,"gaze_"+axis,"Исходная",false,meta.gap],[gaze,"filtered_"+axis,"После фильтра",false,meta.gap]]);
  }
  timeline("Зрительное внимание","%",[[r.attention?.series??[],"visual_pct","В поле"]]);
  timeline("Скорость взгляда","пкс/с",[[gaze,"gaze_speed_px_s","Взгляд",false,meta.gap]]);
  timeline("Положение головы","Доля кадра",[[gaze,"head_x","X",false,meta.gap],[gaze,"head_y","Y",false,meta.gap]]);
  for(const hand of ["left","right"]){
    const control=s.controls.filter(a=>a.hand===hand), raw=s.raw.filter(a=>a.hand===hand);
    const cue=s.stimulus.filter(a=>a.kind==="cue").map(a=>
      a.hand===hand||a.hand==="both"?a:{...a,dx:null,dy:null});
    timeline(words[hand]+" рука · команды","Ось",[[control,"x","X",true],[control,"y","Y",true],
      [cue,"dx","Задание X",true],[cue,"dy","Задание Y",true]]);
    timeline(words[hand]+" рука · до мёртвой зоны","Ось",[[raw,"raw_x","X"],[raw,"raw_y","Y"]]);
  }
}
for(const axis of ["x","y"]){
  const target=track.some(a=>num(a["target_"+axis]));
  if(target||s.stimulus?.some(a=>num(a[axis])))timeline("Цель и взгляд · "+axis.toUpperCase(),"пкс",
    target?[[track,"target_"+axis,"Цель",false,meta.gap],[track,"gaze_"+axis,"Взгляд",false,meta.gap]]:
      [[s.stimulus,axis,"Цель",true,meta.gap],[gaze,"filtered_"+axis,"Взгляд",false,meta.gap]]);
}
timeline("Ошибка слежения","пкс",[[track,"error_px","Ошибка",false,meta.gap]]);
// Скорость только по соседним совместным наблюдениям. Без заполнения пропусков.
const speeds=track.map((a,i)=>{
  const b=track[i-1],row={...a};
  if(!b||cut(a,b,meta.gap)||a.time_ms<=b.time_ms||!num(a.error_px)||!num(b.error_px))return row;
  for(const key of ["target","gaze"]){
    const x=key+"_x",y=key+"_y";
    if([a[x],a[y],b[x],b[y]].every(num))
      row[key+"_speed_px_s"]??=1000*Math.hypot(a[x]-b[x],a[y]-b[y])/(a.time_ms-b.time_ms);
  }
  return row;
});
timeline("Скорости слежения · соседние точки","пкс/с",[[speeds,"target_speed_px_s","Цель",false,meta.gap],
  [speeds,"gaze_speed_px_s","Взгляд",false,meta.gap]]);

// Контур выборочной ковариации с радиусом одно стандартное отклонение.
// Это описательная геометрия облака, не доверительный интервал среднего.
function cloud(){
  const dots=(r.eyes?.series??[]).filter(a=>num(a.dx_px)&&num(a.dy_px));
  if(!dots.length)return;
  const x=dots.map(a=>a.dx_px),y=dots.map(a=>a.dy_px),n=x.length;
  const data=[{x,y,type:"scatter",mode:"markers",name:"Отсчёты",
    marker:{size:5,opacity:.4},hovertemplate:"ΔX %{x:.2f} · ΔY %{y:.2f}<extra></extra>"}];
  const mx=x.reduce((a,b)=>a+b,0)/n,my=y.reduce((a,b)=>a+b,0)/n;
  let xx=0,yy=0,xy=0;
  for(let i=0;i<n;i++){
    xx+=(x[i]-mx)**2;yy+=(y[i]-my)**2;xy+=(x[i]-mx)*(y[i]-my);
  }
  const d=Math.hypot(xx-yy,2*xy);
  if(n>=3&&xx+yy>d){
    const a=Math.sqrt((xx+yy+d)/(2*(n-1))),b=Math.sqrt((xx+yy-d)/(2*(n-1)));
    const theta=.5*Math.atan2(2*xy,xx-yy),c=Math.cos(theta),s=Math.sin(theta);
    const ring={x:[],y:[],name:"Эллипс 1σ",mode:"lines",line:{color:palette[2]},hoverinfo:"skip"};
    for(let i=0;i<=120;i++){
      const t=i*Math.PI/60;
      ring.x.push(mx+a*c*Math.cos(t)-b*s*Math.sin(t));
      ring.y.push(my+a*s*Math.cos(t)+b*c*Math.sin(t));
    }
    data.push(ring);
  }
  const box=section(grid,r.name?.startsWith("fixation")?"Облако фиксации":"Разброс взгляда",
    data.length>1?"Эллипс по выборочной ковариации, не доверительный интервал.":"Недостаточный разброс для эллипса.");
  plot(box,data,"ΔX, пкс","ΔY, пкс",{yaxis:{autorange:"reversed",scaleanchor:"x"}});
}
cloud();
if(!grid.childElementCount)grid.remove();
function frequencyPanel(title,items,pair){
  const entries=Object.entries(items??{});
  if(!entries.length)return;
  const box=section(root,title);
  const field=select(box,pair?"Пара сигналов":"Сигнал",
    entries.map(([key])=>[key,key.split(":").map(term).join(" × ")]));
  const first=entries.find(([,a])=>(pair?a.coherence:a.power)?.some(num));
  if(first)field.value=first[0];
  const area=el(box,"div");
  function draw(){
    area.querySelectorAll(".plot-area").forEach(n=>Plotly.purge(n));
    area.replaceChildren();
    const a=items[field.value],values=pair?a.coherence:a.power;
    const labels=pair?[["Лаг",a.lag_ms," мс"],["Корреляция",a.correlation,""]]:
      [["Доминирующая частота",a.dominant_hz," Гц"],["Амплитуда",a.amplitude,""]];
    note(area,labels.map(([k,v,u])=>k+": "+(num(v)?fmt(v)+u:"—")).join(" · "));
    if(num(a.start_ms)&&num(a.end_ms))note(area,"Фрагмент: "+sec(a.start_ms)+" — "+sec(a.end_ms));
    const status={short:"Короткий фрагмент",flat:"Постоянный сигнал",unresolved:"Пик не разрешён",
      noise:"Шумовой спектр",unstable:"Нестабильный спектр"};
    if(status[a.quality])note(area,status[a.quality]);
    for(const text of a.notes??[])note(area,text);
    if(values?.some(num)&&a.frequency_hz?.length===values.length){
      plot(area,[{x:a.frequency_hz,y:values,mode:values.length===1?"markers":"lines",
        hovertemplate:"%{x:.3f} Гц · %{y:.4g}<extra></extra>"}],"Частота, Гц",pair?"Когерентность":"Плотность, ед.²/Гц",
        pair?{yaxis:{range:[0,1.02]}}:{});
    }else empty(area);
    const z=a.spectrogram;
    if(z?.power?.some(row=>row.some(num))&&z.time_ms?.length&&z.frequency_hz?.length){
      el(area,"h3","Спектрограмма");
      plot(area,[{type:"heatmap",x:z.time_ms.map(t=>num(t)?t/1000:null),y:z.frequency_hz,z:z.power,
        colorscale:"Viridis",colorbar:{thickness:10},hoverongaps:false,
        hovertemplate:"%{x:.2f} с · %{y:.2f} Гц<br>Мощность %{z:.4g}<extra></extra>"}],
        "Время, с","Частота, Гц");
    }
  }
  field.onchange=draw;draw();
}
frequencyPanel("Спектры и спектрограммы",r.spectra?.signals,false);
frequencyPanel("Когерентность",r.spectra?.pairs,true);
const events=carriage?[]:[...s.events];
for(const k of Object.keys(modules))for(const e of r[k]?.events??[])events.push({...e,module:k});
const titles={pause:"Пауза",resume:"Продолжение",block_start:"Начало блока",block_end:"Конец блока",
  rating:"Самооценка",response:"Ответ",period:"Период внимания",decline:"Снижение",
  distraction:"Выход взгляда из поля",disturbance:"Возмущение",abort:"Прервано",cue:"Команда",
  pursuit_threshold_excursion:"Превышение порога ошибки",tracking_loss:"Потеря трекинга",
  pursuit_break:"Срыв слежения",carriage_disturbance:"Возмущение каретки"};
function describe(e){
  return Object.entries(e).filter(([k,v])=>!["event","kind","time_ms","block_id","module","segment"].includes(k)
    &&v!=null&&typeof v!=="object").map(([k,v])=>k==="detail"?v:term(k)+": "+(num(v)?fmt(v):words[v]??v)).join(" · ");
}
if(events.length||!carriage){
  events.sort((a,b)=>a.time_ms-b.time_ms);
  const log=section(root,carriage?"События исследования":"События");
  table(log,["Время, с","Блок","Источник","Событие","Подробности"],events.map(e=>[
    num(e.time_ms)?fmt(e.time_ms/1000):"—",e.block_id,modules[e.module]??"Проба",
    titles[e.event??e.kind]??e.event??e.kind,describe(e)]),"events");
}
const measures=section(root,"Показатели исследования","Прочерк означает отсутствие оценки.");
metrics(measures,r);
"""

_COMPARISON_JS = r"""
const {records,stats}=D;
const unique=values=>[...new Set(values)];
const devices=unique(records.map(r=>r.input));
const keys=unique(records.flatMap(r=>Object.keys(r.features))).sort();
const trialOf=key=>key.split(".")[0];
const trialName=k=>D.trials[k]??(k==="fixation"?"Изменение фиксации":k);
const name=v=>Object.hasOwn(words,v)?words[v]:v;
const label=key=>key.split(".").slice(1).map(k=>modules[k]??term(k)).join(" · ")||key;
const fullLabel=k=>trialName(trialOf(k))+" · "+label(k);
const ci=r=>num(r.ci_low)&&num(r.ci_high)?fmt(r.ci_low)+" … "+fmt(r.ci_high):"—";
const ids=rows=>unique(rows.map(r=>r.participant_id));
const button=(p,text,click)=>{const b=el(p,"button",text);b.onclick=click;return b};
const groups=unique(records.map(r=>r.group)).sort();
const color=g=>palette[groups.indexOf(g)%palette.length];
$("context").textContent=`Участников: ${ids(records).length} · Визитов: ${records.length} · Устройства анализируются раздельно`;
if(!records.length||!keys.length){
  empty(root,"Нет визитов с показателями для сравнения.");
  for(const n of stats.notes??[])note(root,n);
  return;
}
const filters=section(root,"Выбор данных");
const fields=el(filters,"div",null,"filters");
const device=select(fields,"Устройство",devices.map(k=>[k,name(k)]),"device");
const trial=select(fields,"Проба",unique(keys.map(trialOf)).map(k=>[k,trialName(k)]),"trial");
const metric=select(fields,"Показатель",[],"metric");
const dimensions={group:"Группа",participant_id:"Участник",visit_id:"Визит",condition:"Условие",
  conditions:"Условия",order:"Порядок блоков",tracker:"Трекер",visual_conditions:"Условия зрения",
  vision_correction:"Коррекция зрения",dominant_hand:"Ведущая рука",
  gamepad_experience:"Опыт с геймпадом",fatigue_before:"Утомление до пробы"};
const subset=[];
for(const [key,title] of Object.entries(dimensions)){
  const values=unique(records.map(r=>r[key]).filter(v=>v!=null).map(String)).sort();
  if(values.length)subset.push([key,select(fields,title,[["","Все"],...values.map(k=>[k,name(k)])],key)]);
}
const conditions=el(filters,"div",null,"row actions");
const actions=el(filters,"div",null,"row actions");
const counter=el(actions,"output");counter.setAttribute("aria-live","polite");
const buttons=el(actions,"div",null,"row");
const warning="Фильтры меняют описательные графики и выгрузку CSV. Доверительные интервалы, матрица и тесты рассчитаны для полной выборки устройства, не для подвыборки.";
const warn=el(filters,"p",warning,"warn");
const charts=el(root,"div");
const inference=el(root,"div");
let selected=[];
const available=()=>keys.filter(k=>records.some(r=>r.input===device.value&&Object.hasOwn(r.features,k)));
function updateMetrics(preferred){
  const choices=available().filter(k=>trialOf(k)===trial.value);
  metric.replaceChildren();
  choices.forEach(k=>metric.add(new Option(label(k),k)));
  if(choices.includes(preferred))metric.value=preferred;
  else{
    const first=choices.find(k=>records.some(r=>r.input===device.value&&num(r.features[k])));
    if(first)metric.value=first;
  }
}
function updateDevice(preferred){
  const choices=unique(available().map(trialOf));
  trial.replaceChildren();
  choices.forEach(k=>trial.add(new Option(trialName(k),k)));
  if(preferred&&choices.includes(trialOf(preferred)))trial.value=trialOf(preferred);
  updateMetrics(preferred);
}
function download(file,text,type){
  const url=URL.createObjectURL(new Blob([text],{type}));
  const a=el(document.body,"a");a.href=url;a.download=file;a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function csvCell(value){
  let text=value==null?"":String(value);
  if(typeof value==="string"&&/^\s*[=+\-@]/.test(text))text="'"+text;
  return '"'+text.replaceAll('"','""')+'"';
}
function exportRows(){
  const order=["input",...subset.map(([k])=>k)];
  const rows=[[...order,"synthetic",metric.value],...selected.map(r=>[
    ...order.map(k=>r[k]),stats.synthetic??D.synthetic,r.features[metric.value]])];
  download("visits.csv","\ufeff"+rows.map(row=>row.map(csvCell).join(";")).join("\r\n"),"text/csv;charset=utf-8");
}
const primary="carriage.inside_B_pct";
button(buttons,"Сбросить",()=>{
  for(const [,field] of subset)field.value="";
  device.selectedIndex=0;updateDevice(primary);render();
});
const csv=button(buttons,"Визиты · CSV",exportRows);
button(buttons,"Полная статистика · JSON",()=>download("statistics.json",JSON.stringify(stats,null,2),"application/json"));
function clear(p){
  p.querySelectorAll(".plot-area").forEach(n=>Plotly.purge(n));p.replaceChildren();
}
// Ровно одна точка на человека; для пары используются только совместные визиты.
function people(rows,keys){
  const totals=new Map();
  for(const r of rows){
    if(!keys.every(k=>num(r.features[k])))continue;
    const id=r.participant_id;
    if(!totals.has(id))totals.set(id,{id,group:r.group,n:0,values:keys.map(()=>0)});
    const p=totals.get(id);p.n++;
    keys.forEach((k,i)=>p.values[i]+=r.features[k]);
  }
  return Array.from(totals.values(),p=>({...p,values:p.values.map(v=>v/p.n)}));
}
const rowsFor=key=>(stats[key]??[]).filter(r=>r.input===device.value||(devices.length===1&&!r.input));
const forMetric=key=>rowsFor(key).filter(r=>r.metric===metric.value);
function distribution(samples,grid){
  const hist=[],boxes=[];
  for(const group of groups){
    const data=samples.filter(p=>p.group===group);
    if(!data.length)continue;
    const values=data.map(p=>p.values[0]),style={name:name(group),marker:{color:color(group)}};
    hist.push({...style,type:"histogram",x:values,opacity:.68,bingroup:"shared",
      hovertemplate:"%{x} · участников: %{y}<extra>%{fullData.name}</extra>"});
    boxes.push({...style,type:"box",y:values,boxpoints:"all",jitter:.35,pointpos:0,
      text:data.map(p=>p.id),hovertemplate:"%{text}: %{y:.4g}<extra>%{fullData.name}</extra>"});
  }
  plot(section(grid,"Распределение"),hist,"Значение","Участники",{barmode:"overlay"});
  plot(section(grid,"Разброс по участникам","Точки — люди, ящик — квартильный размах, черта — медиана."),
    boxes,"Группа","Значение",{showlegend:false});
}
function visitCurves(){
  const repeated=ids(selected).map(id=>selected.filter(r=>r.participant_id===id))
    .filter(rows=>rows.length>1&&rows.some(r=>num(r.features[metric.value])));
  if(repeated.length)plot(section(charts,"Повторные измерения",fullLabel(metric.value)),
    repeated.map(rows=>({name:rows[0].participant_id,mode:"lines+markers",x:rows.map((_,i)=>i+1),
      y:rows.map(r=>r.features[metric.value]??null),text:rows.map(r=>r.visit_id)})),
    "Визит в выборке","Значение",{xaxis:{dtick:1}});
  const channels=r=>r.curves?.[trial.value]??{};
  const choices=unique(selected.flatMap(r=>Object.keys(channels(r))));
  if(!choices.length)return;
  const title=k=>k.startsWith("psd:")?"Спектр · "+term(k.slice(4)):term(k);
  const box=section(charts,"Сравнение траекторий и спектров",
    "Каждая линия — визит. Временные ряды прорежены для просмотра. Выделите интервал для увеличения. Это не меняет статистику.");
  const field=select(box,"Сигнал",choices.map(k=>[k,title(k)]),"channel");
  const area=el(box,"div");
  function draw(){
    clear(area);
    const k=field.value,psd=k.startsWith("psd:");
    const traces=[];
    for(const r of selected){
      const points=channels(r)[k];
      if(!points?.length)continue;
      traces.push({name:name(r.group)+" · "+r.participant_id.slice(2,9)+" / "+r.visit_id.slice(2,9),
        mode:"lines",line:{color:color(r.group)},x:points.map(p=>p[0]),y:points.map(p=>p[1]),connectgaps:false});
    }
    plot(area,traces,psd?"Частота, Гц":"Время, с",psd?"Плотность, ед.²/Гц":
      k==="visual_pct"?"Взгляд в поле, %":k.endsWith("magnitude")?"Команда, ед.":"Положение / ошибка, пкс",
      {showlegend:traces.length<=8,hovermode:"x"});
  }
  field.onchange=draw;draw();
}
function quality(){
  const panel=section(charts,"Качество измерений","Доступность выбранного показателя и валидность взгляда по визитам. Пропуски исключены из расчётов.");
  const key=metric.value,valid=trial.value+".eyes.valid_pct";
  const data=[];
  for(const group of groups){
    const rows=selected.filter(r=>r.group===group);
    if(!rows.length)continue;
    const missing=rows.filter(r=>!num(r.features[key])).length;
    const ratios=rows.map(r=>r.features[valid]).filter(num);
    data.push([name(group),rows.length,missing,people(rows,[key]).length+" / "+ids(rows).length,
      ratios.length?fmt(ratios.reduce((a,b)=>a+b,0)/ratios.length):"—"]);
  }
  table(panel,["Группа","Визиты","Нет значения","Людей с оценкой","Средняя валидность, %"],data);
}
function scatter(p,pairs){
  const choices=unique(pairs.map(r=>JSON.stringify([r.metric_a,r.metric_b]))).map(s=>JSON.parse(s));
  if(!choices.length)return;
  const box=section(p,"Рассеяние · независимые источники",
    "Заранее заданные пары измерений. Каждая точка — среднее человека по визитам с обеими оценками. Связь не означает причинность.");
  const field=select(box,"Пара: X и Y",choices.map(([a,b],i)=>[i,fullLabel(a)+" × "+fullLabel(b)]),"pair");
  const area=el(box,"div");
  function draw(){
    clear(area);
    const pair=choices[Number(field.value)],samples=people(selected,pair);
    note(area,"X — "+fullLabel(pair[0])+" · Y — "+fullLabel(pair[1]));
    if(!samples.length)return empty(area,"Нет совместных измерений.");
    const data=[];
    for(const g of groups){
      const rows=samples.filter(p=>p.group===g);
      if(rows.length)data.push({name:name(g),type:"scatter",mode:"markers",marker:{size:10,color:color(g),opacity:.8},
        x:rows.map(p=>p.values[0]),y:rows.map(p=>p.values[1]),text:rows.map(p=>p.id),
        hovertemplate:"%{text}<br>X: %{x:.4g} · Y: %{y:.4g}<extra>%{fullData.name}</extra>"});
    }
    plot(area,data,"X","Y");
  }
  field.onchange=draw;draw();
}
function matrix(pairs){
  if(!pairs.length)return;
  const panel=section(inference,"Матрица корреляций · полная выборка",
    "Только заданные пары между участниками. Пустые клетки — нет оценки. Для расчёта нужны вариация и не менее пяти полных наблюдений.");
  const row=el(panel,"div",null,"filters");
  const group=select(row,"Группа",unique(pairs.map(r=>r.group)).map(g=>[g,name(g)]),"matrixGroup");
  const method=select(row,"Метод",unique(pairs.map(r=>r.method)).map(k=>[k,k==="pearson"?"Пирсон":"Спирмен"]),"method");
  const area=el(panel,"div");
  function draw(){
    clear(area);
    const cells=pairs.filter(r=>r.method===method.value&&r.group===group.value);
    const variables=unique(cells.flatMap(r=>[r.metric_a,r.metric_b]));
    const ticks=variables.map((_,i)=>"М"+(i+1));
    const z=variables.map(()=>variables.map(()=>null));
    for(const c of cells){
      const a=variables.indexOf(c.metric_a),b=variables.indexOf(c.metric_b);
      z[a][b]=z[b][a]=c.r;
    }
    if(cells.some(c=>num(c.r))){
      plot(area,[{type:"heatmap",x:ticks,y:ticks,z,zmin:-1,zmax:1,hoverongaps:false,
        colorscale:[[0,"#a74332"],[.5,"#f2f6f7"],[1,"#007772"]],colorbar:{thickness:10},
        texttemplate:"%{z:.2f}",hovertemplate:"%{x} × %{y}: %{z:.3f}<extra></extra>"}],
        "","",{yaxis:{autorange:"reversed"}});
    }else empty(area,"Нет оценок для выбранной группы и метода.");
    variables.forEach((k,i)=>note(area,ticks[i]+" — "+fullLabel(k)));
    const code=k=>ticks[variables.indexOf(k)];
    table(area,["Пара","n","Коэффициент","95% ДИ","p","p Холма"],cells.map(c=>[
      code(c.metric_a)+" × "+code(c.metric_b),c.n,fmt(c.r),ci(c),fmt(c.p),fmt(c.p_adjusted)]));
  }
  group.onchange=method.onchange=draw;draw();
}
function statistics(pairs,filtered){
  const full=section(inference,"Статистика · полная выборка устройства",name(device.value)+" · "+fullLabel(metric.value));
  if(filtered)el(full,"p",warning,"warn");
  const summaries=forMetric("summary");
  table(full,["Группа","n","Среднее","95% ДИ","Медиана","SD","Q1","Q3"],summaries.map(r=>[
    name(r.group),r.n,fmt(r.mean),ci(r),fmt(r.median),fmt(r.sd),fmt(r.q1),fmt(r.q3)]));
  const intervals=summaries.filter(r=>num(r.mean)&&num(r.ci_low)&&num(r.ci_high));
  if(intervals.length)plot(full,[{type:"scatter",mode:"markers",marker:{size:10},
    x:intervals.map(r=>name(r.group)),y:intervals.map(r=>r.mean),
    error_y:{type:"data",symmetric:false,array:intervals.map(r=>r.ci_high-r.mean),
      arrayminus:intervals.map(r=>r.mean-r.ci_low)}}],"Группа","Среднее и 95% ДИ",{xaxis:{type:"category"}});
  for(const [source,title] of [["contrasts","Между группами"],["paired","Парные разности"]]){
    const rows=forMetric(source);
    if(!rows.length)continue;
    el(full,"h3",title);
    table(full,["Сравнение","Разность","95% ДИ","Эффект","p","p Холма"],rows.map(r=>[
      source==="paired"?name(r.group):name(r.group_a)+" − "+name(r.group_b)+(r.primary?" · основное":""),
      fmt(r.difference),ci(r),fmt(r.effect),fmt(r.p),fmt(r.p_adjusted)]));
  }
  const repeat=forMetric("repeatability");
  if(repeat.length){
    el(full,"h3","Повторяемость");
    table(full,["Группа","Люди","Визиты","ICC","Внутриличностное SD","Предел"],repeat.map(r=>[
      name(r.group),r.n,r.visits,fmt(r.icc),fmt(r.within_sd),fmt(r.repeatability_limit)]));
  }
  for(const model of rowsFor("models")){
    const box=el(full,"details");el(box,"summary","Смешанная модель удержания · n = "+fmt(model.n));
    if(model.status!=="ok")note(box,model.status);
    else{
      note(box,"Опорная группа: "+name(model.reference));
      table(box,["Коэффициент","Оценка","95% ДИ","p","p Холма"],model.coefficients.map(c=>[
        c.term,fmt(c.estimate),ci(c),fmt(c.p),fmt(c.p_adjusted)]));
    }
  }
  for(const text of stats.notes??[])note(full,text);
  matrix(pairs);
}
function render(){
  clear(charts);clear(inference);conditions.replaceChildren();
  const variants=[["carriage.inside_A_pct","A · с подсветкой"],["carriage.inside_B_pct","B · без подсветки"],
    ["carriage.delta_pp","Разность A − B"]].filter(([k])=>records.some(r=>r.input===device.value&&num(r.features[k])));
  conditions.hidden=!variants.length;
  if(variants.length){
    el(conditions,"small","Условия удержания");
    const links=el(conditions,"div",null,"row");
    for(const [key,text] of variants){
      const b=button(links,text,()=>{updateDevice(key);render()});
      b.setAttribute("aria-pressed",String(metric.value===key));
    }
  }
  const filtered=subset.some(([,s])=>s.value!=="");
  warn.hidden=!filtered;
  selected=records.filter(r=>r.input===device.value&&subset.every(([k,s])=>!s.value||String(r[k])===s.value));
  const samples=people(selected,[metric.value]);
  counter.textContent=`Визитов: ${selected.length} · Участников: ${ids(selected).length} · С оценкой: ${samples.length}`;
  csv.disabled=!selected.length;
  const overview=section(charts,metric.value?fullLabel(metric.value):"Показатель не выбран",
    "Одна оценка на участника — среднее по доступным визитам.");
  if(samples.length)distribution(samples,el(charts,"div",null,"grid"));
  else empty(overview,"Нет измерений для этой выборки.");
  visitCurves();
  quality();
  const pairs=rowsFor("correlations").filter(r=>r.level==="between");
  scatter(charts,pairs);
  statistics(pairs,filtered);
}
device.onchange=()=>{updateDevice(metric.value);render()};
trial.onchange=()=>{updateMetrics();render()};
metric.onchange=render;
for(const [,field] of subset)field.onchange=render;
updateDevice(primary);render();
"""
