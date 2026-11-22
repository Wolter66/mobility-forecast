"""Схема архитектуры системы -> docs/img/architecture.png (python docs/architecture.py)."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "img" / "architecture.png"
C = {"src": "#dbe9f6", "ing": "#fde9d2", "store": "#e2f0d9", "proc": "#ece2f4", "ml": "#fbe0e0",
     "ui": "#fff2cc", "edge": "#4d4d4d"}

fig, ax = plt.subplots(figsize=(16, 9.2), dpi=150)
ax.set_xlim(0, 160)
ax.set_ylim(0, 92)
ax.axis("off")


def box(x, y, w, h, title, lines=(), color="#ffffff", fs=10.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=color, ec=C["edge"], lw=1.1))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=fs,
            fontweight="bold" if bold else "normal")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.6 - i * 3.3, line, ha="center", va="top", fontsize=8.6, color="#333333")
    return (x, y, w, h)


def arrow(a, b, text=None, rad=0.0, side="lr"):
    (x1, y1, w1, h1), (x2, y2, w2, h2) = a, b
    if side == "lr":
        p1, p2 = (x1 + w1 + 0.6, y1 + h1 / 2), (x2 - 0.6, y2 + h2 / 2)
    elif side == "tb":
        p1, p2 = (x1 + w1 / 2, y1 - 0.6), (x2 + w2 / 2, y2 + h2 + 0.6)
    else:  # bt
        p1, p2 = (x1 + w1 / 2, y1 + h1 + 0.6), (x2 + w2 / 2, y2 - 0.6)
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.2, color=C["edge"],
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 1.2, text, ha="center", fontsize=7.8, color="#555555")


def elbow(points, text=None):
    """Стрелка-ломаная по точкам (обходит блоки по зазорам между колонками)."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=C["edge"], lw=1.2)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=13, lw=1.2,
                                 color=C["edge"]))
    if text:
        ax.text(points[1][0], points[1][1] + 1.2, text, fontsize=7.8, color="#555555")


def column(x, title):
    ax.text(x, 89.5, title, ha="center", fontsize=12, fontweight="bold", color="#222222")


column(13, "Источники")
column(43, "Загрузка")
column(75, "Хранение (DuckDB + Parquet)")
column(110, "Обработка и модели")
column(145, "Представление")

s1 = box(1, 69, 24, 17, "Divvy trip data", ["S3, CSV в zip, раз в месяц", "журнал событий", "с координатами"], C["src"])
s2 = box(1, 51, 24, 14, "Open-Meteo", ["REST API, JSON", "архив и прогноз погоды"], C["src"])
s3 = box(1, 30, 24, 17, "GBFS Divvy", ["REST API, JSON", "состояние станций", "каждые 15 минут"], C["src"])
s4 = box(1, 15, 24, 11, "Chicago Data Portal", ["GeoJSON: 77 районов"], C["src"])
s5 = box(1, 1, 24, 10, "holidays", ["праздники US/IL"], C["src"])

ing = box(31, 30, 24, 40, "src/ingest", ["инкрементальная загрузка", "идемпотентная запись", "(tmp + rename, upsert)",
                                         "повторы, таймауты, 429/5xx", "сбой источника не роняет", "остальные",
                                         "", "журнал load_log"], C["ing"])
for s in (s1, s2, s3, s4, s5):
    arrow(s, ing)

raw = box(62, 64, 26, 20, "raw", ["divvy/YYYYMM.parquet", "weather_daily, stations,", "gbfs_status, areas, holidays"], C["store"])
stg = box(62, 42, 26, 17, "staging", ["point_area (точка → район)", "trips_clean (очистка)", "dq_report (качество)"], C["store"])
mart = box(62, 22, 26, 15, "mart", ["daily_area", "район × день + погода"], C["store"])
srv = box(62, 2, 26, 15, "service", ["load_log, pipeline_runs", "model_registry, experiments", "monitoring_*, forecasts"], C["store"])
arrow(ing, raw, rad=-0.15)
arrow(raw, stg, side="tb")
arrow(stg, mart, side="tb")

feat = box(96, 68, 28, 17, "features.py", ["лаги, окна, календарь,", "погода, журнал поездок;", "один код: обучение и прогноз"], C["proc"])
mod = box(96, 50, 28, 15, "Модели", ["наивная · Ridge · LightGBM", "CV по времени + отложенная", "Optuna: подбор + журнал"], C["ml"])
reg = box(96, 30, 28, 15, "Реестр и мониторинг", ["PSI-дрейф, WAPE на новых", "данных; переобучение,", "вывод в эксплуатацию, откат"], C["ml"])
exp = box(96, 14, 28, 12, "Интерпретация", ["SHAP, PDP/ICE,", "лето vs зима"], C["ml"])
elbow([(88.6, 29.5), (92, 29.5), (92, 76.5), (95.4, 76.5)])
arrow(feat, mod, side="tb")
arrow(mod, reg, side="tb")
arrow(reg, exp, side="tb")
elbow([(95.4, 33), (93.5, 33), (93.5, 12), (88.6, 12)])

ui = box(131, 44, 27, 34, "Streamlit-дашборд", ["прогноз на завтра (карта)", "факт и прогноз + метрики", "сравнение моделей",
                                               "объяснение прогноза", "мониторинг и версии", "эксперименты",
                                               "данные и загрузки"], C["ui"])
snap = box(131, 21.5, 27, 14, "dashboard.duckdb", ["снимок БД после каждого", "запуска пайплайна"], C["store"])
orc = box(131, 0, 27, 17, "Оркестрация", ["make all · src.pipeline", "cron · Планировщик Windows", "config.yaml + .env"], "#eeeeee")
elbow([(88.6, 6), (128, 6), (128, 29), (130.4, 29)])
arrow(snap, ui, side="bt")
arrow(orc, snap, side="bt")
ax.text(143.5, 18.4, "запуск по расписанию", ha="right", fontsize=7.8, color="#555555")

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(OUT)
