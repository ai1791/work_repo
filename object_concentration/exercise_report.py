"""Автономный отчёт по общей шкале интерактивной сессии."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

from object_concentration.exercise_storage import _atomic_file


# Повторённые в timeline состояния физики не нужны на строках других потоков.
# В файле имена полей хранятся один раз, а строки остаются в порядке координатора.
_COMMON = ("source", "time_ms", "block_id", "feedback_enabled")
_FIELDS = {
    "physics": ("distance_to_target", "object_inside", "disturbance_id",
                "left_x", "left_y", "right_x", "right_y", "object_x", "object_y"),
    "controls": ("hand", "x", "y", "input_event", "input_applied_time_ms", "input_latency_ms"),
    "gaze": ("segment", "filtered_x", "filtered_y", "gaze_speed_px_s", "fixation_id",
             "left_activation_time_ms", "right_activation_time_ms", "left_active", "right_active",
             "fixation_duration_ms", "on_object", "on_target", "transition_ms", "gaze_distance_object"),
    "events": ("event", "detail"),
    "scores": ("concentration_score",),
}


def _finite(value):
    """Пропуск должен разрывать линию, а не превращаться в нулевое измерение."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite(item) for item in value]
    return value


def _payload(metadata: dict, timeline: list[dict], metrics: dict) -> str:
    fields = {source: _COMMON + keys for source, keys in _FIELDS.items()}
    if metrics.get("research"):
        from .research_report import _research_data

        fields["physics"] += ("segment", "disturbance_x", "disturbance_y")
        fields["controls"] += ("segment",)
        metrics = {**metrics, "research": _research_data(metrics["research"])}
    rows = []
    for row in timeline:
        source = row.get("source")
        if source not in fields or _finite(row.get("time_ms")) is None:
            continue
        if source == "gaze" and not row.get("gaze_valid"):
            # Оставляем метку времени даже при потере трекинга.
            row = {key: row.get(key) for key in (*_COMMON, "segment", "left_activation_time_ms",
                                                 "right_activation_time_ms", "left_active", "right_active")}
        rows.append([_finite(row.get(key)) for key in fields[source]])

    meta = {key: metadata.get(key) for key in (
        "synthetic", "status", "order", "width", "height", "geometry", "analysis", "calibration"
    )}
    data = {"meta": _finite(meta), "metrics": _finite(metrics), "fields": fields, "rows": rows}
    # Даже внутри application/json последовательность закрытия script разбирает HTML-парсер.
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def write_report(path: Path, metadata: dict, timeline: list[dict], metrics: dict, *, replay=None) -> None:
    """Записать report.html в каталог сессии, не обращаясь к сети или исходным CSV."""
    from plotly.offline import get_plotlyjs

    payload = _payload(metadata, timeline, metrics)
    bundle = get_plotlyjs()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    page, app = _PAGE, _APP
    if metrics.get("research"):
        from .research_report import _STYLE, _carriage_script

        page = page.replace("</style>", _STYLE + "</style>")
        app = app.replace("// research details", _carriage_script())
    before, _, after = page.partition("<!-- replay -->")
    with _atomic_file(path / "report.html") as report:
        report.write(before)
        if replay:
            # Не загружаем целиком длинную видеозапись в память экспортёра.
            report.write('<div id="player"><video id="replay" muted playsinline preload="auto" '
                         'aria-label="Повтор упражнения" src="data:video/mp4;base64,')
            with replay.open("rb") as video:
                while chunk := video.read(3 * 65536):
                    report.write(base64.b64encode(chunk).decode("ascii"))
            report.write(_PLAYER)
        report.writelines((after, '<script id="session" type="application/json">', payload,
                           "</script>\n<script>", bundle, "</script>\n<script>", app,
                           "</script>\n</body></html>"))


_PLAYER = """"></video>
  <div class="tools" id="transport">
    <button id="play" disabled>Старт</button>
    <output id="position">0,00 с</output>
    <input type="range" id="seek" min="0" value="0" step="0.001" disabled aria-label="Позиция видео">
    <select id="rate" aria-label="Скорость воспроизведения">
      <option value="0.25">0,25×</option><option value="0.5">0,5×</option>
      <option value="1" selected>1×</option><option value="1.5">1,5×</option>
      <option value="2">2×</option>
    </select>
  </div>
  <p class="note" id="videoHint">Жёлтое кольцо — взгляд. Индикаторы рук показывают направление и
  величину команды. Щёлкните по графику, чтобы перейти к моменту записи.</p>
</div>"""


_PAGE = """<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Удержание объекта · Отчёт о сессии</title>
<style>
:root{--ink:#132e40;--muted:#52697a;--teal:#007772;--blue:#3859b0;--edge:#d9e4e9;
  --paper:white;--bg:#eff4f6;--amber:#b45309;--plum:#874aa0}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",Arial,sans-serif;
  font-variant-numeric:tabular-nums}
main{max-width:1296px;margin:auto;padding:32px clamp(12px,3vw,42px) 56px}
h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(28px,4vw,44px);line-height:1.18;letter-spacing:-.03em}
h2{font-size:22px;line-height:1.3;letter-spacing:-.02em}
h3{font-size:17px;font-weight:600}
header{background:#123245;color:white;padding:clamp(20px,4vw,42px);border-radius:18px}
header p{margin-top:12px;color:#cfe4ec}
#synthetic{display:inline-block;background:#ffdfa5;color:#683208;padding:4px 12px;
  border-radius:6px;font-weight:600;margin-bottom:14px}
[hidden]{display:none!important}
.panel,#cards>div{background:var(--paper);border:1px solid var(--edge);border-radius:14px;
  min-width:0;padding:clamp(14px,2vw,24px)}
.panel,.pair,#cards{margin-top:18px}
#cards,.pair{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
#cards>div{padding:18px}
#cards strong{display:block;font-size:clamp(20px,2.2vw,30px);letter-spacing:-.025em;
  font-weight:600;margin-top:6px;line-height:1.25}
#cards strong.missing{font-size:18px;font-weight:400;color:var(--muted)}
#cards small{margin-top:4px;display:block}
.pair{grid-template-columns:1fr 1fr;gap:18px}
.pair .panel{margin:0}
small,.note,.legend,#pages{font-size:14px;color:var(--muted)}
.note{margin-top:6px}
.line,.legend,.tools,.pager{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.line,.pager{justify-content:space-between}
.legend{gap:5px 18px;margin:4px 0}
.legend span:before{content:"";display:inline-block;width:16px;border-top:3px solid var(--color);
  vertical-align:middle;margin-right:6px}
.legend span.dash:before{border-top-style:dashed}
.chart{height:175px;position:relative}
.chart>.plot{height:100%}
.chart:has(.empty){height:64px}
.cursor{position:absolute;inset:5px auto 32px 0;width:1px;background:#132e40;
  pointer-events:none;z-index:2;display:none}
figure{padding:16px 0 6px;border-top:1px solid var(--edge)}
#toolbar{background:white;position:sticky;top:0;z-index:5;padding:12px 0;gap:8px}
#time{font-weight:600;min-width:76px;color:var(--teal)}
#player{margin:0 0 16px}
#replay{display:block;width:100%;max-height:min(43vh,440px);background:#102a3c;
  border-radius:10px;cursor:pointer}
#transport{padding:12px 0 4px;gap:14px}
#transport #play{width:90px;background:var(--teal);border-color:var(--teal);color:white;font-weight:600}
#transport #play:hover:not(:disabled){background:#005c59}
#seek{flex:1;min-width:90px;accent-color:var(--teal);height:28px;cursor:pointer}
#position{font-size:14px;min-width:74px}
@media(max-width:520px){#seek{order:4;flex-basis:100%}#rate{margin-left:auto}}
button,select{font:inherit;font-size:14px;color:var(--ink);padding:8px 12px;background:white;
  border:1px solid #b9ccd4;border-radius:8px;cursor:pointer;min-height:38px;max-width:100%}
button:not(:disabled):hover,select:hover{background:#e5f6f4;border-color:var(--teal)}
button:disabled{cursor:default;opacity:.48}
:focus-visible{outline:3px solid #267aa9;outline-offset:2px}
.split{display:flex;border-radius:6px;overflow:hidden;height:18px;margin:12px 0}
.split i{background:var(--teal)}
.split i+i{background:var(--blue)}
#hands,#summary{margin:16px 0 10px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:14px;width:100%;text-align:right}
td,th{padding:10px 8px;border-bottom:1px solid var(--edge)}
th{font-weight:600;background:#f3f7f9}
td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#f6fbfc}
#heat{height:300px}
.empty{display:grid;place-content:center;color:var(--muted);background:#f7fafb;border-radius:8px}
#journal{margin-top:16px;text-align:left;min-width:610px;table-layout:fixed}
#journal td{overflow-wrap:anywhere}
#journal th:nth-child(1){width:112px}
#journal th:nth-child(2){width:80px}
#journal th:nth-child(3){width:118px}
#journal button{font-variant-numeric:tabular-nums;color:var(--teal);border:0;
  background:#eaf6f5;font-weight:600;min-width:86px}
#journal button:hover{text-decoration:underline}
.pager{margin-top:16px}
@media(max-width:940px){#cards{grid-template-columns:1fr 1fr}.pair{grid-template-columns:1fr}}
@media(max-width:540px){main{padding-top:12px}#cards{gap:8px}#cards>div{padding:12px}
  h2{font-size:19px}#toolbar h2{width:100%}#heat{height:240px}#cards small{font-size:13px}}
</style></head>
<body><main>
<header>
  <span id="synthetic" hidden>Синтетические данные</span>
  <h1>Удержание объекта</h1>
  <p id="context"></p>
  <p>Индекс сосредоточенности — экспериментальная оценка, а не медицинское заключение.</p>
</header>
<section id="cards" aria-label="Итоги сессии"></section>
<section class="panel" id="dynamics">
  <div class="line" id="toolbar">
    <h2>Динамика сессии</h2>
    <div class="tools"><output id="time"></output><button id="reset">Вся сессия</button></div>
  </div>
  <p class="note" style="margin-bottom:16px">Время в секундах без пауз. Наведите курсор для точных значений.
  Выделите интервал на любом графике, чтобы увеличить его на всех шкалах.</p>
  <!-- replay -->
  <div id="charts"></div>
</section>
<div class="pair">
  <section class="panel"><h2>Вклад рук</h2>
    <p class="note">Доля управляющего воздействия до сложения команд</p><div id="hands"></div>
    <div class="scroll"><table id="handStats"></table></div>
    <p class="note" id="overlap"></p>
  </section>
  <section class="panel"><h2>Тепловая карта взгляда</h2>
    <p class="note">Число отсчётов в ячейке поля. Контур — каретка и проём цели.</p>
    <div id="heat"></div>
    <p class="note" id="sampling"></p>
  </section>
</div>
<section class="panel"><h2>Эффект подсветки</h2>
  <p id="summary"></p><div class="scroll"><table id="comparison"></table></div>
  <p class="note">Разность удержания: с подсветкой (A) минус без неё (B), в процентных пунктах.
  Сравнение описывает эту сессию и не доказывает причинную связь.</p>
</section>
<section class="panel">
  <div class="line"><h2>Общая шкала</h2>
    <select id="filter" aria-label="Фильтр общей шкалы">
      <option value="all">Все записи</option><option value="key">Ключевые события</option>
    </select>
  </div>
  <p class="note">Нажмите время записи, чтобы перейти к её участку на графиках.</p>
  <div class="scroll"><table id="journal">
    <thead><tr><th>Время, с</th><th>Блок</th><th>Источник</th><th>Событие или измерение</th></tr></thead>
    <tbody id="entries"></tbody>
  </table></div>
  <div class="pager"><span id="pages" aria-live="polite"></span>
    <div class="tools"><button id="prev">Назад</button><button id="next">Далее</button></div>
  </div>
</section>
<noscript>Для просмотра автономного отчёта включите JavaScript.</noscript>
</main>
"""


_APP = r"""
(()=>{
"use strict";
const $ = id => document.getElementById(id);
const {meta, metrics:m, fields, rows} = JSON.parse($("session").textContent);
$("session").remove();
const none = "Нет данных", num = Number.isFinite;
const fmt = (v, units="", digits=1) => num(v) ? v.toFixed(digits).replace(".", ",") + units : none;
const sec = v => num(v) ? fmt(v/1000, " с", 2) : none;
const pct = v => fmt(v," %");
const px = v => fmt(v," пкс");
const score = v => fmt(v,"",2);
const teal="#007772", blue="#3859b0", amber="#b45309", plum="#874aa0", gray="#536a79";
function add(parent, tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  parent.append(el);
  return el;
}
function empty(el) {
  el.classList.add("empty");
  el.textContent = none;
}
const sources = {physics:"Объект", controls:"Управление", gaze:"Взгляд", scores:"Индекс", events:"События"};
const streams = {physics:[], controls:[], gaze:[], scores:[], events:[]};
// Общая шкала и графики ссылаются на одни и те же записи, включая границы блоков.
let end = (m.duration_ms || 0)/1000;
for (let i=0; i<rows.length; i++) {
  const values = rows[i], row = {};
  fields[values[0]].forEach((key,j) => row[key]=values[j]);
  row.t = row.time_ms/1000;
  rows[i] = row;
  streams[row.source].push(row);
  end = Math.max(end,row.t);
}
const {physics, gaze, controls, scores} = streams;
const hands=m.hands || {}, left=hands.left || {}, right=hands.right || {};
const comparison=m.comparison || {}, a=comparison.A || {}, b=comparison.B || {};
const delta=comparison.comparable!==false && num(a.inside_pct) && num(b.inside_pct)
  ? a.inside_pct-b.inside_pct : null;
const diff = num(delta) ? (delta>=.05 ? "+" : "") + fmt(Math.abs(delta)<.05 ? 0 : delta," п. п.") : none;
const valid = gaze.length ? pct(m.valid_pct) : none;
$("synthetic").hidden=!meta.synthetic;
const status = {completed:"Завершена", complete:"Завершена", finished:"Завершена", aborted:"Прервана",
  interrupted:"Прервана", recording:"Незавершённая запись", error:"Ошибка записи", partial:"Неполная запись"};
$("context").textContent=["Сессия", status[meta.status] || meta.status,
  meta.order && "Порядок блоков: "+meta.order].filter(Boolean).join(" · ");
function card(label, value, note) {
  const el=add($("cards"),"div");
  add(el,"small",label);
  add(el,"strong",value,value===none ? "missing" : "");
  if (note) add(el,"small",note);
}
card("Длительность",sec(m.duration_ms),"Без пауз и тренировки");
card("Удержание",pct(m.inside_pct),"Время внутри цели");
if(m.research){
  const focus=m.research.attention?.metrics??{};
  card("Взгляд в рабочей области",pct(focus.visual_pct),"Доля пригодного времени");
  card("Начало устойчивого периода",sec(focus.onset_ms),"Пик: "+sec(focus.peak_ms));
}else{
  card("Средний индекс",score(m.mean_score),"Максимум: "+score(m.max_score));
  card("Начало сосредоточенности",sec(m.onset_ms),"Пик: "+sec(m.peak_ms));
}
card("Левая рука",pct(left.share_pct),"Доля управления");
card("Правая рука",pct(right.share_pct),"Доля управления");
card("Качество взгляда",valid,"Валидные отсчёты");
card("Эффект подсветки",diff,"Удержание A − B");
$("sampling").textContent=gaze.length ? [
  "Частота: "+fmt(m.gaze_hz," Гц"), "Разрывы: "+fmt(m.gaze_gaps,"",0),
  "Фиксации: "+fmt(m.fixations,"",0), "Средняя длительность: "+sec(m.mean_fixation_ms),
  "Средняя скорость: "+fmt(m.mean_gaze_speed_px_s," пкс/с"),
  "Максимум: "+fmt(m.max_gaze_speed_px_s," пкс/с"),
  meta.calibration && "Медиана ошибки калибровки: "+px(meta.calibration.median_error_px)
].filter(Boolean).join(" · ") : "";

function stats(id, headings, data) {
  const table=$(id), head=add(add(table,"thead"),"tr"), body=add(table,"tbody");
  for (const label of headings) add(head,"th",label);
  for (const values of data) {
    const tr=add(body,"tr");
    for (const value of values) add(tr,"td",value);
  }
}
if (num(left.share_pct) && num(right.share_pct) && left.share_pct+right.share_pct>0) {
  const labels=add($("hands"),"div",null,"line");
  add(labels,"strong","Левая · "+pct(left.share_pct)).style.color=teal;
  add(labels,"strong","Правая · "+pct(right.share_pct)).style.color=blue;
  const bar=add($("hands"),"div",null,"split");
  for (const hand of [left,right]) add(bar,"i").style.flex=String(hand.share_pct);
} else $("hands").textContent=none;
stats("handStats",["Показатель","Левая","Правая"],[
  ["Активации","activations",v=>fmt(v,"",0)],["Активность","active_ms",sec],
  ["Средняя активация","mean_activation_ms",sec],["Полезные действия","useful_pct",pct],
  ["Средняя реакция","reaction_ms",sec]
].map(([name,key,format])=>[name,format(left[key]),format(right[key])]));
$("overlap").textContent="Одновременно: "+sec(hands.simultaneous_ms)+" · Взаимная компенсация: "+sec(hands.cancellation_ms);
$("summary").textContent=comparison.summary || none;
stats("comparison",["Показатель","С подсветкой · A","Без подсветки · B"],[
  ["Длительность","duration_ms",sec],["Удержание","inside_pct",pct],
  ["Среднее расстояние","mean_distance",px],["Среднее квадратическое отклонение","rmse",px],
  ["Выходы из цели","exits",v=>fmt(v,"",0)],["Средний индекс","mean_score",score],
  ["Время возврата","mean_return_ms",sec],["Максимальное удержание","max_hold_ms",sec],
  ["Валидные отсчёты взгляда","valid_pct",pct],["Взгляд на объекте","on_object_pct",pct],
  ["Взгляд на каретке","on_target_pct",pct],["Средняя фиксация","mean_fixation_ms",sec],
  ["Средняя скорость взгляда","mean_gaze_speed_px_s",v=>fmt(v," пкс/с")],
  ["Перевод между объектом и кареткой","mean_transition_ms",sec]
].map(([name,key,format])=>[name,format(a[key]),format(b[key])]));

// На границах блоков состояния независимы: сброс объекта не считается возвратом.
const lanes=["Импульс","Объект","Взгляд","Левая","Правая","Возврат"];
const marks=["Возмущение","Выход из цели","Взгляд на объекте","Активация левой руки",
  "Активация правой руки","Возврат в цель"];
const points=lanes.map(()=>[]);
function mark(r,n) {
  points[n].push(r.t);
  (r.marks ||= []).push(marks[n]);
}
physics.forEach((r,i)=>{
  const prev=physics[i-1]?.block_id===r.block_id ? physics[i-1] : null;
  if (r.disturbance_id>0 && r.disturbance_id!==prev?.disturbance_id) mark(r,0);
  if (prev?.object_inside===true && r.object_inside===false) mark(r,1);
  if (prev?.object_inside===false && r.object_inside===true) mark(r,5);
});
gaze.forEach((r,i)=>{
  const prev=gaze[i-1];
  if (r.on_object && (!prev?.on_object || prev.block_id!==r.block_id || prev.segment!==r.segment)) mark(r,2);
});
for (const r of controls) {
  if (r.input_event==="press") mark(r,r.hand==="left" ? 3 : 4);
}

const config={responsive:true,displayModeBar:false,doubleClick:false,scrollZoom:false,showTips:false};
const font={family:"Segoe UI, Arial, sans-serif",size:12,color:gray};
const margin={l:76,r:18,t:5,b:32};
const charts=[];
const full=[0,Math.max(end,0.1)];
const video=$("replay");
let range=full, selected=null;
function cursor(t) {
  const visible=num(t) && t>=range[0] && t<=range[1];
  $("time").textContent=visible ? fmt(t," с",3) : "";
  for (const {plot,rule} of charts) {
    rule.style.display=visible ? "block" : "none";
    if (visible) rule.style.left=(margin.l+(plot.clientWidth-margin.l-margin.r)*(t-range[0])/(range[1]-range[0]))+"px";
  }
}
function zoom(next,origin=null) {
  if (!next.every(num) || next[1]<=next[0]) return;
  range=next;
  for (const {plot} of charts) {
    const current=plot.layout.xaxis.range;
    if (plot!==origin && (current[0]!==next[0] || current[1]!==next[1]))
      Plotly.relayout(plot,{"xaxis.range":[...next]});
  }
  cursor(selected);
}
$("reset").onclick=()=>{selected=video ? video.currentTime : null;zoom(full)};
window.addEventListener("resize",()=>cursor(selected));

function sync(t) {
  selected=Math.min(end,Math.max(0,t));
  if (video) {
    $("position").textContent=fmt(selected," с",2);
    $("seek").value=selected;
  }
  if (selected<range[0] || selected>range[1]) {
    const width=range[1]-range[0];
    const start=Math.max(0,Math.min(selected-width*.2,full[1]-width));
    zoom([start,Math.min(start+width,full[1])]);
  } else cursor(selected);
}
function seek(t) {
  if (video && !video.error) {
    video.pause();
    video.currentTime=Math.max(0,Math.min(t,end));
  }
  sync(t);
}
function setupVideo() {
  const play=$("play"), slider=$("seek"), speed=$("rate");
  let raf;
  function ready() {
    slider.max=end;
    play.disabled=slider.disabled=false;
    sync(video.currentTime);
  }
  function failed() {
    play.disabled=slider.disabled=speed.disabled=true;
    $("videoHint").textContent="Браузер не смог открыть H.264. Откройте replay.mp4 в видеоплеере.";
  }
  function follow() {
    sync(video.currentTime);
    if (!video.paused) raf=requestAnimationFrame(follow);
  }
  video.onloadedmetadata=ready;
  video.onerror=failed;
  video.onplay=()=>{play.textContent="Пауза";cancelAnimationFrame(raf);follow()};
  video.onpause=()=>{play.textContent="Старт";cancelAnimationFrame(raf);sync(video.currentTime)};
  video.onseeked=()=>sync(video.currentTime);
  video.onended=()=>sync(end);
  play.onclick=video.onclick=()=>{
    if (video.paused) video.play().catch(e=>{if (e.name!=="AbortError") failed()});
    else video.pause();
  };
  speed.onchange=()=>{video.playbackRate=Number(speed.value)};
  slider.oninput=()=>seek(Number(slider.value));
  if (video.error) failed();
  else if (video.readyState>=1) ready();
}
function chart(title,series,options={}) {
  const fig=add($("charts"),"figure");
  add(fig,"h3",title);
  const legend=add(fig,"div",null,"legend");
  const panel=add(fig,"div",null,"chart"), plot=add(panel,"div",null,"plot");
  const data=series.filter(s=>s.y.some(num));
  if (!data.length) {empty(plot);return}
  const axis={gridcolor:"#e1eaee",zerolinecolor:"#b9c9d1",tickfont:font};
  const layout={margin,font,showlegend:false,dragmode:"zoom",hovermode:options.hover || "x",separators:", ",
    hoverlabel:{font:{family:font.family,size:13}},shapes:options.shapes || [],
    xaxis:{...axis,type:"linear",range:[...full],ticksuffix:" с",nticks:7},
    yaxis:{...axis,fixedrange:true,nticks:5,...options.axis}};
  for (const [name,color,dashed] of options.labels || data.map(s=>[s.name,s.line.color,s.line.dash])) {
    const label=add(legend,"span",name,dashed && dashed!=="solid" ? "dash" : "");
    label.style.setProperty("--color",color);
  }
  // Одиночный отсчёт между пропусками нельзя увидеть в режиме lines.
  for (const s of data.filter(s=>s.mode==="lines")) {
    const x=[], y=[];
    s.y.forEach((v,i)=>{
      if (num(v) && !num(s.y[i-1]) && !num(s.y[i+1])) {x.push(s.x[i]);y.push(v)}
    });
    if (x.length) data.push({...s,mode:"markers",x,y,hoverinfo:"skip",hovertemplate:null});
  }
  Plotly.newPlot(plot,data,layout,config);
  const rule=add(panel,"div",null,"cursor");
  charts.push({plot,rule});
  plot.on("plotly_relayout",e=>{
    const next=e["xaxis.range"];
    if ("xaxis.range[0]" in e) zoom([e["xaxis.range[0]"],e["xaxis.range[1]"]],plot);
    else if (next && (next[0]!==range[0] || next[1]!==range[1])) zoom(next,plot);
    else if (e["xaxis.autorange"]) zoom(full);
  });
  function position(e) {
    const x=e.clientX-plot.getBoundingClientRect().left-margin.l;
    const f=x/(plot.clientWidth-margin.l-margin.r);
    return f>=0 && f<=1 ? range[0]+(range[1]-range[0])*f : null;
  }
  panel.addEventListener("pointermove",e=>{
    if (!video || video.paused) cursor(position(e) ?? selected);
  });
  panel.addEventListener("pointerleave",()=>cursor(selected));
  if (video) panel.addEventListener("pointerdown",e=>{
    const t=position(e);
    if (!e.isPrimary || e.button!==0 || t===null) return;
    // При перетаскивании Plotly перекрывает панель слоем захвата.
    const finish=up=>{
      window.removeEventListener("pointerup",finish,true);
      window.removeEventListener("pointercancel",finish,true);
      if (up.type==="pointerup" && Math.hypot(up.clientX-e.clientX,up.clientY-e.clientY)<4) seek(t);
    };
    window.addEventListener("pointerup",finish,true);
    window.addEventListener("pointercancel",finish,true);
  },true);
}

// Для старых журналов физики без segment границу сохраняет событие паузы.
const pauses=m.research ? streams.events.filter(r=>r.event==="pause"||r.event==="resume") : [];
// Один общий массив времени на поток. Разрывы не соединяем интерполяцией.
function lines(source) {
  const samples=[];
  let boundary=0;
  source.forEach((r,i)=>{
    const p=source[i-1];
    let paused=false;
    while (boundary<pauses.length && pauses[boundary].time_ms<=r.time_ms) {
      paused=true;boundary++;
    }
    if (p && (paused || p.block_id!==r.block_id || p.segment!==r.segment ||
        (r.source==="gaze" && r.time_ms-p.time_ms>(meta.analysis?.gaze_gap_ms ?? 150)) ||
        (r.source==="scores" && r.time_ms-p.time_ms>(meta.analysis?.step_ms ?? 100)+1e-6))) samples.push(null);
    samples.push(r);
  });
  const x=samples.map(r=>r?.t ?? null);
  return (name,color,get,unit="",style={})=>{
    const y=samples.map(r=>r ? get(r) : null);
    return {type:"scatter",x,y,name,mode:y.length<2 ? "markers" : "lines",
      line:{color,width:2,...style},marker:{color},connectgaps:false,
      hovertemplate:`%{x:.3f} с<br>${name}: %{y:.2f}${unit}<extra></extra>`};
  };
}
const index=lines(scores), motion=lines(physics), eye=lines(gaze);
const threshold=meta.analysis?.threshold ?? 70;
const bands=[];
const labels=[["Индекс",teal]];
for (const pair of m.periods || []) {
  if (!Array.isArray(pair) || pair.length!==2 || !pair.every(num)) continue;
  bands.push({type:"rect",x0:pair[0]/1000,x1:pair[1]/1000,yref:"paper",y0:0,y1:1,
    line:{width:0},fillcolor:"#d3efeb",layer:"below"});
}
if (bands.length) labels.push(["Периоды сосредоточенности","#8acfc6"]);
if (num(threshold)) {
  bands.push({type:"line",xref:"paper",x0:0,x1:1,y0:threshold,y1:threshold,line:{color:gray,width:1,dash:"dash"}});
  labels.push(["Порог "+score(threshold),gray,true]);
}
for (const [name,t,color] of [["Начало",m.onset_ms,blue],["Пик",m.peak_ms,amber]]) {
  if (!num(t)) continue;
  bands.push({type:"line",x0:t/1000,x1:t/1000,yref:"paper",y0:0,y1:1,line:{color,width:2,dash:"dot"}});
  labels.push([name+" "+sec(t),color,true]);
}
chart(m.research?"Прежний индекс · включает точность управления":"Сосредоточенность · 0–100",[index("Индекс",teal,r=>r.concentration_score)],
  {labels,shapes:bands,axis:{range:[-3,103]}});
if (m.research) {
  const stream=key=>lines((m.research[key]?.series || []).filter(r=>num(r.time_ms))
    .map(r=>({...r,t:r.time_ms/1000})));
  const visual=stream("attention"), motor=stream("motor");
  const periods=(m.research.attention?.events??[]).filter(e=>e.event==="period"||e.event==="distraction")
    .map(e=>({type:"rect",yref:"paper",x0:e.time_ms/1000,x1:e.end_ms/1000,y0:0,y1:1,
             fillcolor:e.event==="period"?teal:amber,opacity:.15,line:{width:0},layer:"below"}));
  const peak=m.research.attention?.metrics?.peak_ms;
  if(num(peak))periods.push({type:"line",yref:"paper",x0:peak/1000,x1:peak/1000,y0:0,y1:1,
                            line:{color:blue,width:2,dash:"dot"}});
  chart("Зрительное внимание · % времени в поле",[
    visual("Взгляд в поле",plum,r=>r.visual_pct," %")
  ],{axis:{range:[-3,103]},shapes:periods,labels:[["Устойчивый период",teal],["Выход из поля",amber],["Пик",blue,true]]});
  chart("Проекции команд к цели",[
    motor("Левая",teal,r=>r.left_goal),motor("Правая",blue,r=>r.right_goal)
  ]);
  chart("Остатки команд рук",[
    motor("Левая",teal,r=>r.left_residual),motor("Правая",blue,r=>r.right_residual)
  ]);
  const coupled=stream("coupling");
  chart("Остаточная активность и скорость взгляда",[
    coupled("Остаток рук",amber,r=>r.residual),
    coupled("Скорость взгляда",plum,r=>r.gaze_speed_px_s," пкс/с")
  ]);
  chart("Отклонение взгляда от объекта · пкс",[
    coupled("Отклонение",blue,r=>r.gaze_delta_px," пкс")
  ]);
  chart("Остановки взгляда",[
    coupled("Остановка",teal,r=>r.stopped?1:0)
  ],{axis:{range:[-0.05,1.15]}});
  chart("Внешнее возмущение · пкс/с²",[
    motion("X",amber,r=>r.disturbance_x," пкс/с²"),
    motion("Y",plum,r=>r.disturbance_y," пкс/с²")
  ]);
}
chart("Расстояние до цели и попадания · пкс",[
  motion("До цели",blue,r=>r.distance_to_target," пкс"),
  motion("Внутри цели",teal,r=>r.object_inside ? r.distance_to_target : null," пкс",{width:4})
],{axis:{rangemode:"tozero"}});
function directions(hand,title,color) {
  // Нажатие и отпускание могут прийти между двумя кадрами физики.
  const activeBlocks=new Set(controls.filter(r=>r.hand===hand).map(r=>r.block_id));
  const edges=new Set(physics.filter((r,i)=>r.block_id!==physics[i-1]?.block_id ||
    r.block_id!==physics[i+1]?.block_id));
  const signal=lines(rows.filter(r=>r.source==="controls" ? r.hand===hand :
    r.source==="physics" && (!activeBlocks.has(r.block_id) || edges.has(r))));
  return ["x","y"].map(axis=>signal(title+" "+axis.toUpperCase(),color,
    r=>r.source==="controls" ? r[axis] : r[hand+"_"+axis],"",
    {shape:"hv",dash:axis==="x" ? "solid" : "dot"}));
}
chart("Активность рук и направления · +X вправо, +Y вниз",[
  ...directions("left","Левая",teal),...directions("right","Правая",blue)
],{axis:{range:[-1.12,1.12]}});
const fixation=eye("Фиксация",amber,r=>r.fixation_id>0 ? r.filtered_x : null," пкс",{width:5});
chart("Координаты взгляда и фиксации · пкс",[
  eye("X",blue,r=>r.filtered_x," пкс"),eye("Y",teal,r=>r.filtered_y," пкс"),fixation
]);
chart("Скорость перевода взгляда · пкс/с",[
  eye("Скорость",plum,r=>r.gaze_speed_px_s," пкс/с")
],{axis:{rangemode:"tozero"}});
// У каждого сигнала своя дорожка; всплывающая подсказка показывает исходные пиксели.
function track(series,lane) {
  let max=1;
  for (const v of series.y) if (num(v)) max=Math.max(max,v);
  series.customdata=series.y;
  series.y=series.y.map(v=>num(v) ? lane+.32-.64*v/max : null);
  series.hovertemplate=series.hovertemplate.replace("%{y:","%{customdata:");
  return series;
}
const tracks=[
  track(motion("Объект → цель",blue,r=>r.distance_to_target," пкс"),1),
  track(eye("Взгляд → объект",plum,r=>r.gaze_distance_object," пкс"),2)
];
const events=points.map((x,i)=>({
  type:"scatter",x,y:x.map(()=>i),name:marks[i],mode:"markers",
  marker:{size:9,color:[amber,"#ba4051",plum,teal,blue,"#428040"][i],symbol:"diamond"},
  hovertemplate:marks[i]+" · %{x:.3f} с<extra></extra>"
}));
chart("Последовательность событий · расстояния в своих масштабах",[...tracks,...events],
  {hover:"closest",labels:tracks.filter(s=>s.y.some(num)).map(s=>[s.name,s.line.color]),
    axis:{tickmode:"array",tickvals:lanes.map((_,i)=>i),ticktext:lanes,range:[5.6,-.6]}});

function heatmap() {
  const {width:w,height:h,geometry:g}=meta;
  if (!(w>0 && h>0)) return empty($("heat"));
  const nx=60, ny=Math.max(1,Math.round(nx*h/w)), dx=w/nx, dy=h/ny;
  const z=Array.from({length:ny},()=>Array(nx).fill(0));
  let count=0;
  for (const {filtered_x:x,filtered_y:y} of gaze) {
    if (!num(x) || !num(y) || x<0 || y<0 || x>w || y>h) continue;
    z[Math.min(ny-1,Math.floor(y/dy))][Math.min(nx-1,Math.floor(x/dx))]++;
    count++;
  }
  if (!count) return empty($("heat"));
  const shapes=[];
  if (g && [g.target_x,g.target_y,g.gap_width,g.gap_height,g.bar_height].every(num)) {
    const l=g.target_x-g.gap_width/2, r=g.target_x+g.gap_width/2;
    const top=g.target_y-g.gap_height/2, bottom=g.target_y+g.gap_height/2;
    function rect(y0,y1,dash) {
      shapes.push({type:"rect",x0:l,x1:r,y0,y1,
        line:{color:"#18354a",width:1.5,dash},fillcolor:dash==="dot" ? "transparent" : "rgba(19,46,64,.12)"});
    }
    rect(top-g.bar_height,top,"solid");rect(bottom,bottom+g.bar_height,"solid");rect(top,bottom,"dot");
  }
  const axis={fixedrange:true,constrain:"domain",showgrid:false,zeroline:false,nticks:5};
  Plotly.newPlot($("heat"),[{type:"heatmap",z,x0:dx/2,y0:dy/2,dx,dy,zmin:0,
    colorscale:[[0,"#f0f6f8"],[.12,"#98ded2"],[.4,teal],[.75,"#f9bc56"],[1,"#ca4838"]],
    colorbar:{thickness:10,len:.8},hovertemplate:"X: %{x:.0f} · Y: %{y:.0f}<br>Отсчётов: %{z}<extra></extra>"}],
    {margin:{l:40,r:48,t:10,b:32},font,shapes,xaxis:{...axis,range:[0,w]},
      yaxis:{...axis,range:[h,0],scaleanchor:"x",scaleratio:1}},config);
}
heatmap();

const eventNames={pause:"Пауза",resume:"Продолжение",block_start:"Начало блока",block_end:"Конец блока",
  enter:"Возврат в цель",exit:"Выход из цели",disturbance_start:"Начало возмущения",disturbance_end:"Конец возмущения",
  session_start:"Начало сессии",session_end:"Конец сессии",abort:"Сессия прервана"};
function describe(r) {
  const parts=[...(r.marks || [])];
  if (r.source==="events") parts.push(eventNames[r.event] || r.event,r.detail);
  if (r.source==="scores") parts.push(score(r.concentration_score));
  if (r.source==="physics") {
    parts.push("X "+px(r.object_x),"Y "+px(r.object_y),"Расстояние: "+px(r.distance_to_target));
    if (r.object_inside!=null) parts.push(r.object_inside ? "В цели" : "Вне цели");
  }
  if (r.source==="controls") {
    const action={press:"Нажатие",change:"Изменение",release:"Отпускание"};
    parts.push(r.hand==="left" ? "Левая" : "Правая",action[r.input_event],
      "X "+score(r.x),"Y "+score(r.y),num(r.input_applied_time_ms)
        ? "Применено: "+fmt(r.input_applied_time_ms/1000," с",3)+" (через "+fmt(r.input_latency_ms," мс")+")"
        : "Заменено до шага физики");
  }
  if (r.source==="gaze") {
    if (num(r.filtered_x) && num(r.filtered_y)) {
      parts.push("X "+px(r.filtered_x),"Y "+px(r.filtered_y),fmt(r.gaze_speed_px_s," пкс/с"));
      if (r.fixation_id>0) parts.push("Фиксация №"+r.fixation_id+": "+sec(r.fixation_duration_ms));
      if (num(r.transition_ms)) parts.push("Перевод: "+sec(r.transition_ms));
      if (r.on_target) parts.push("На цели");
    } else parts.push(none);
    for (const [key,label] of [["left","Левая"],["right","Правая"]]) {
      const activation=r[key+"_activation_time_ms"];
      if (num(activation)) parts.push(label+(r[key+"_active"] ? " активна с " : " · последнее включение ")
        +fmt(activation/1000," с",3));
    }
  }
  return parts.filter(Boolean).join(" · ") || none;
}
function jump(t) {
  seek(t);
  const start=Math.max(0,Math.min(t-3,full[1]-6));
  zoom([start,Math.min(start+6,full[1])]);
  $("dynamics").scrollIntoView({block:"start"});
}
for (const [id,label] of Object.entries(sources)) add($("filter"),"option",label).value=id;
let subset=rows, offset=0;
const size=30;
function page() {
  const body=$("entries");
  body.replaceChildren();
  for (const r of subset.slice(offset,offset+size)) {
    const tr=add(body,"tr");
    const link=add(add(tr,"td"),"button",fmt(r.t,"",3));
    link.onclick=()=>jump(r.t);
    add(tr,"td",[r.block_id,r.feedback_enabled==null ? "" : r.feedback_enabled ? "A" : "B"].join(" "));
    add(tr,"td",sources[r.source]);
    add(tr,"td",describe(r));
  }
  $("prev").disabled=offset===0;
  $("next").disabled=offset+size>=subset.length;
  $("pages").textContent=subset.length ? `${offset+1}–${Math.min(offset+size,subset.length)} из ${subset.length}` : none;
}
$("filter").onchange=()=>{
  const key=$("filter").value;
  subset=key==="all" ? rows : rows.filter(r=>key==="key" ? r.source==="events" || r.marks : r.source===key);
  offset=0;page();
};
$("prev").onclick=()=>{offset-=size;page()};
$("next").onclick=()=>{offset+=size;page()};
page();
if (video) setupVideo();
// research details
})();
"""
