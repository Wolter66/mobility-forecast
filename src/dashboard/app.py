"""Дашборд диспетчера велопроката: streamlit run src/dashboard/app.py (make dashboard).

Читает снимок базы (data/dashboard.duckdb), который пайплайн обновляет после каждого запуска,
поэтому дашборд обновляется автоматически (кэш — cache_ttl_seconds из config.yaml).
Каждый блок отвечает на один вопрос пользователя — вопрос написан в заголовке блока.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from shapely import wkt  # noqa: E402
from shapely.geometry import mapping  # noqa: E402

from src import registry  # noqa: E402
from src.config import load_config  # noqa: E402
from src.explain import explain_one, partial_dependence  # noqa: E402
from src.features import build_features  # noqa: E402

CFG = load_config()
DB = ROOT / CFG["dashboard"]["snapshot_db"]
TTL = CFG["dashboard"]["cache_ttl_seconds"]
MODEL_NAMES = {"seasonal_naive": "Наивный (неделю назад)", "ridge": "Ridge", "lightgbm": "LightGBM"}
FEATURE_NAMES = {
    "lag_1": "спрос вчера", "lag_2": "спрос позавчера", "lag_7": "спрос неделю назад", "lag_14": "спрос 2 нед. назад",
    "lag_21": "спрос 3 нед. назад", "lag_28": "спрос 4 нед. назад", "same_dow_mean_4w": "тот же день недели, ср. 4 нед.",
    "roll_mean_7": "среднее за 7 дней", "roll_mean_28": "среднее за 28 дней", "roll_std_7": "разброс за 7 дней",
    "trend_7_28": "тренд неделя/месяц", "share_member_7": "доля подписчиков", "share_electric_7": "доля электровелосипедов",
    "median_duration_7": "медианная длительность", "active_stations_28": "активные станции", "dow": "день недели",
    "month": "месяц", "is_weekend": "выходной", "is_holiday": "праздник", "holiday_near": "рядом с праздником",
    "doy_sin": "сезон (sin)", "doy_cos": "сезон (cos)", "temperature_2m_mean": "температура средняя",
    "temperature_2m_max": "температура макс.", "apparent_temperature_mean": "ощущаемая температура",
    "precipitation_sum": "осадки, мм", "precipitation_hours": "часы осадков", "snowfall_sum": "снег, см",
    "wind_speed_10m_max": "ветер макс.", "sunshine_duration": "солнце, с", "area_num": "район",
}
COLORS = {"факт": "#1f1f1f", "seasonal_naive": "#9e9e9e", "ridge": "#f28e2b", "lightgbm": "#4e79a7"}

st.set_page_config(page_title="Велопрокат Чикаго: прогноз спроса", page_icon="🚲", layout="wide")


def fname(f: str) -> str:
    return FEATURE_NAMES.get(f, f)


@st.cache_data(ttl=TTL)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    except duckdb.CatalogException:
        return pd.DataFrame()
    finally:
        con.close()


@st.cache_data(ttl=TTL)
def geojson() -> dict:
    areas = q("select area_num, name, geometry from areas")
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"area_num": int(r.area_num), "name": r.name},
         "geometry": mapping(wkt.loads(r.geometry))} for r in areas.itertuples()]}


def area_map(df: pd.DataFrame, value: str, title: str, log_scale: bool = True, scale: str = "YlOrRd") -> go.Figure:
    d = df.copy()
    d["color"] = np.log10(d[value].clip(lower=1)) if log_scale else d[value]
    fig = px.choropleth(d, geojson=geojson(), locations="area_num", featureidkey="properties.area_num",
                        color="color", color_continuous_scale=scale, hover_name="area_name",
                        hover_data={value: ":,.0f", "color": False, "area_num": False}, projection="mercator")
    fig.update_geos(fitbounds="locations", visible=False)
    ticks = [1, 10, 100, 1000, 5000]
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=520, title=title,
                      coloraxis_colorbar=dict(title="", tickvals=np.log10(ticks) if log_scale else None,
                                              ticktext=[f"{t:,}" for t in ticks] if log_scale else None))
    return fig


@st.cache_resource(ttl=TTL)
def production_model():
    con = duckdb.connect(str(DB), read_only=True)
    try:
        row = con.execute("select * from model_registry where status = 'production'").df()
    finally:
        con.close()
    if row.empty:
        return None, None, None
    row = row.iloc[0].to_dict()
    return row, registry.load_model(row), json.loads(row["features"])


@st.cache_data(ttl=TTL)
def features_frame() -> pd.DataFrame:
    mart = q("select * from daily_area order by area_num, date")
    areas = sorted(q("select area_num from areas").area_num.tolist())
    return build_features(mart, CFG, areas)


# ---------------------------------------------------------------- боковая панель
areas_df = q("select area_num, name as area_name from areas order by name")
if areas_df.empty:
    st.error("Снимок базы не найден. Запустите `make all` (или `python -m src.pipeline`).")
    st.stop()
area_names = dict(zip(areas_df.area_num, areas_df.area_name))
last_date = pd.Timestamp(q("select max(date) d from daily_area").d.iloc[0])

st.sidebar.title("🚲 Divvy · Чикаго")
page = st.sidebar.radio("Раздел", ["Прогноз на завтра", "Факт и прогноз", "Сравнение моделей",
                                   "Объяснение прогноза", "Мониторинг и версии", "Эксперименты",
                                   "Данные и загрузки"])
st.sidebar.caption(f"Фактические данные по **{last_date:%d.%m.%Y}**  \n"
                   f"Снимок базы: {datetime.fromtimestamp(DB.stat().st_mtime):%d.%m.%Y %H:%M}")
if st.sidebar.button("Обновить данные"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()


# ---------------------------------------------------------------- 1. прогноз
if page == "Прогноз на завтра":
    fc = q("""select f.*, a.name as area_name from forecasts f join areas a using (area_num)
              where (forecast_date, created_at) in (select forecast_date, max(created_at) from forecasts
                    where forecast_date = (select max(forecast_date) from forecasts) group by 1)""")
    if fc.empty:
        st.warning("Прогноза ещё нет — запустите пайплайн.")
        st.stop()
    day = pd.Timestamp(fc.forecast_date.iloc[0])
    week_ago = q("select area_num, n_trips as week_ago from daily_area where date = ?", (day - pd.Timedelta(days=7),))
    fc = fc.merge(week_ago, on="area_num", how="left")
    fc["change"] = fc.y_pred - fc.week_ago
    prod, _, _ = production_model()

    st.title(f"Прогноз спроса на {day:%d.%m.%Y} ({['пн', 'вт', 'ср', 'чт', 'пт', 'сб', 'вс'][day.day_of_week]})")
    st.caption(f"Модель v{prod['version']} ({MODEL_NAMES.get(prod['model'], prod['model'])}), "
               f"погода: {fc.weather_source.iloc[0]}")
    c1, c2, c3, c4 = st.columns(4)
    total, total_week = fc.y_pred.sum(), fc.week_ago.sum()
    c1.metric("Поездок по городу", f"{total:,.0f}".replace(",", " "),
              f"{(total / total_week - 1):+.0%} к тому же дню неделю назад" if total_week else None)
    c2.metric("80% интервал", f"{fc.lo.sum():,.0f} – {fc.hi.sum():,.0f}".replace(",", " "))
    c3.metric("Типичная ошибка модели", f"±{prod['valid_wape']:.0%}", help="WAPE на последних 28 днях обучения")
    top = fc.sort_values("y_pred", ascending=False).iloc[0]
    c4.metric("Самый загруженный район", top.area_name, f"{top.y_pred:,.0f} поездок".replace(",", " "),
              delta_color="off")

    left, right = st.columns([1, 1.15])
    with left:
        st.subheader("Где завтра будет спрос?")
        st.plotly_chart(area_map(fc, "y_pred", "Прогноз поездок по районам"), width="stretch")
    with right:
        st.subheader("Куда перевезти велосипеды?")
        st.caption("Районы с наибольшим изменением спроса к тому же дню неделю назад")
        ch = pd.concat([fc.nlargest(8, "change"), fc.nsmallest(8, "change")]).sort_values("change")
        fig = px.bar(ch, x="change", y="area_name", orientation="h", color=ch.change > 0,
                     color_discrete_map={True: "#59a14f", False: "#e15759"},
                     labels={"change": "изменение, поездок", "area_name": ""})
        fig.update_layout(showlegend=False, height=520, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Сколько велосипедов готовить по районам?")
    sel = st.multiselect("Районы", sorted(fc.area_name), placeholder="все районы")
    t = fc[fc.area_name.isin(sel)] if sel else fc
    t = t.sort_values("y_pred", ascending=False)[["area_name", "y_pred", "lo", "hi", "week_ago", "change"]]
    t.columns = ["Район", "Прогноз", "Нижняя граница (80%)", "Верхняя граница (80%)", "Неделю назад", "Изменение"]
    st.dataframe(t.round(0), hide_index=True, width="stretch")


# ---------------------------------------------------------------- 2. факт и прогноз
elif page == "Факт и прогноз":
    st.title("Насколько прогнозу можно доверять?")
    hold = q("""select p.model, p.date, p.area_num, p.y_true, p.y_pred from predictions p
                where p.run_id = (select max(run_id) from model_runs) and p.stage = 'holdout'""")
    live = q("""select 'production v' || model_version as model, date, area_num, y_true, y_pred
                from live_predictions""")
    data = pd.concat([hold, live], ignore_index=True)
    data["date"] = pd.to_datetime(data.date)
    models = sorted(data.model.unique(), key=lambda m: (not m.startswith("production"), m))
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    chosen = c1.multiselect("Модели", models, default=[m for m in models if m in ("lightgbm", "seasonal_naive")
                                                       or m.startswith("production")] or models[:1],
                            format_func=lambda m: MODEL_NAMES.get(m, m))
    area = c2.selectbox("Район", ["весь город", *sorted(area_names.values())])
    period = c3.date_input("Период", (data.date.min().date(), data.date.max().date()),
                           min_value=data.date.min().date(), max_value=data.date.max().date())
    d = data[data.model.isin(chosen)]
    if isinstance(period, tuple) and len(period) == 2:
        d = d[(d.date >= pd.Timestamp(period[0])) & (d.date <= pd.Timestamp(period[1]))]
    if area != "весь город":
        num = [k for k, v in area_names.items() if v == area][0]
        d = d[d.area_num == num]
    if d.empty:
        st.info("Нет данных для выбранных условий.")
        st.stop()
    series = d.groupby(["model", "date"])[["y_true", "y_pred"]].sum().reset_index()
    fig = go.Figure()
    fact = series.drop_duplicates("date").sort_values("date")
    fig.add_scatter(x=fact.date, y=fact.y_true, name="факт", line=dict(color="#1f1f1f", width=2.5))
    for m in chosen:
        s = series[series.model == m]
        fig.add_scatter(x=s.date, y=s.y_pred, name=MODEL_NAMES.get(m, m),
                        line=dict(color=COLORS.get(m, "#4e79a7" if m.startswith("prod") else None), width=1.5))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="поездок в день",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Какова ошибка на выбранном срезе?")
    rows = []
    for m in chosen:
        s = d[d.model == m]
        err = (s.y_true - s.y_pred).abs()
        daily = s.assign(err=err).groupby("date").agg(y=("y_true", "sum"), e=("err", "sum"))
        rows.append({"Модель": MODEL_NAMES.get(m, m), "WAPE": f"{err.sum() / s.y_true.sum():.1%}",
                     "MAE, поездок на район в день": round(err.mean(), 1),
                     "Сумма ошибок за день": round(daily.e.mean()), "Спрос за день": round(daily.y.mean())})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Holdout (июль–сентябрь 2026) — модели исследования; production vN — версии в эксплуатации "
               "на фактических данных после конца обучения.")


# ---------------------------------------------------------------- 3. модели
elif page == "Сравнение моделей":
    st.title("Какая модель лучше и насколько?")
    runs = q("select * from model_runs where run_id = (select max(run_id) from model_runs)")
    cv = runs[runs.stage == "cv"].groupby("model")[["wape", "mae", "rmse"]].agg(["mean", "std"])
    hold = runs[runs.stage == "holdout"].set_index("model")
    order = [m for m in ["seasonal_naive", "ridge", "lightgbm"] if m in hold.index]
    base = hold.loc["seasonal_naive", "wape"]
    table = pd.DataFrame({
        "Модель": [MODEL_NAMES[m] for m in order],
        "CV WAPE": [f"{cv.loc[m, ('wape', 'mean')]:.1%} ± {cv.loc[m, ('wape', 'std')]:.1%}" for m in order],
        "Отложенная WAPE": [f"{hold.loc[m, 'wape']:.1%}" for m in order],
        "Отложенная MAE": [round(hold.loc[m, "mae"], 1) for m in order],
        "Отложенная RMSE": [round(hold.loc[m, "rmse"], 1) for m in order],
        "Лучше наивного": [f"{1 - hold.loc[m, 'wape'] / base:.0%}" for m in order],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    best = hold.loc[order].wape.idxmin()
    st.success(f"**{MODEL_NAMES[best]}** ошибается на {hold.loc[best, 'wape']:.1%} спроса — "
               f"на {1 - hold.loc[best, 'wape'] / base:.0%} меньше, чем наивный прогноз «как неделю назад». "
               f"В среднем это {hold.loc[best, 'mae']:.0f} поездок на район в день.")
    st.subheader("Устойчиво ли преимущество в разные сезоны?")
    f = runs[runs.stage == "cv"].sort_values("valid_start")
    f["окно"] = pd.to_datetime(f.valid_start).dt.strftime("%d.%m.%y") + "–" + pd.to_datetime(f.valid_end).dt.strftime("%d.%m.%y")
    fig = px.bar(f, x="окно", y="wape", color="model", barmode="group",
                 color_discrete_map=COLORS, labels={"wape": "WAPE", "окно": "окно валидации", "model": ""})
    fig.for_each_trace(lambda t: t.update(name=MODEL_NAMES.get(t.name, t.name)))
    fig.update_layout(yaxis_tickformat=".0%", height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Какие группы признаков дают качество?")
    abl = q("select * from ablation where run_id = (select max(run_id) from ablation)")
    if not abl.empty:
        a = abl[abl.group != "все признаки"].assign(pp=lambda x: x.delta_wape * 100).sort_values("pp")
        fig = px.bar(a, x="pp", y="group", orientation="h", color=a.pp > 0,
                     color_discrete_map={True: "#e15759", False: "#59a14f"},
                     labels={"pp": "изменение WAPE без группы признаков, п.п.", "group": ""})
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------- 4. объяснение
elif page == "Объяснение прогноза":
    st.title("Почему модель дала такой прогноз?")
    prod, model, cols = production_model()
    feats = features_frame()
    feats = feats.dropna(subset=["lag_28"])
    c1, c2 = st.columns(2)
    area = c1.selectbox("Район", sorted(area_names.values()), index=sorted(area_names.values()).index("Near North Side"))
    num = [k for k, v in area_names.items() if v == area][0]
    dmin, dmax = feats.date.min().date(), feats.date.max().date()
    day = c2.date_input("Дата", dmax, min_value=dmin, max_value=dmax)
    row = feats[(feats.date == pd.Timestamp(day)) & (feats.area_num.astype(int) == num)]
    table, base, pred = explain_one(model, cols, row)
    fact = row.iloc[0]["target"]
    st.markdown(f"Базовый уровень модели **{base:,.0f}** поездок → прогноз **{pred:,.0f}**"
                + (f", факт **{fact:,.0f}**" if pd.notna(fact) else "") + f" (модель v{prod['version']})")
    top = table.head(12).copy()
    rest = table.iloc[12:]
    top["label"] = [f"{fname(f)} = {v:.1f}" if isinstance(v, (int, float, np.floating)) else f"{fname(f)} = {v}"
                    for f, v in zip(top.feature, top.value)]
    log_link = "×" in top.effect_text.iloc[0]
    x = top.contribution if log_link else top.effect  # лог. шкала: ×2 и ×0.5 — столбцы одной длины
    fig = go.Figure(go.Bar(x=x[::-1], y=top.label[::-1], orientation="h", text=top.effect_text[::-1],
                           marker_color=["#59a14f" if v > 0 else "#e15759" for v in x[::-1]]))
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title="множитель к базовому уровню (лог. шкала)" if log_link else "влияние, поездок")
    if log_link:
        ticks = [m for m in (0.25, 0.5, 1, 2, 4, 8, 16, 32) if np.log(m) <= x.max() + 0.5 and np.log(m) >= x.min() - 0.5]
        fig.update_xaxes(tickvals=np.log(ticks), ticktext=[f"×{m:g}" for m in ticks])
    st.caption("Базовый уровень — средний прогноз модели по всем районам и дням. Множители показывают, во сколько "
               "раз признаки выбранного района и дня изменяют его: прогноз = база × множитель₁ × множитель₂ × …")
    st.subheader("Что повлияло на прогноз сильнее всего?")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Остальные {len(rest)} признаков вместе: "
               + (f"×{np.exp(rest.contribution.sum()):.2f}" if "×" in top.effect_text.iloc[0]
                  else f"{rest.effect.sum():+.0f} поездок"))

    st.subheader("Какие признаки важны в целом — по трём независимым способам?")
    imp = q("select feature, share, method from explain_importance")
    g = imp[imp.method.str.startswith("SHAP")]
    top_f = g.nlargest(12, "share").feature.tolist()
    imp = imp[imp.feature.isin(top_f)].assign(name=lambda x: x.feature.map(fname))
    fig = px.bar(imp, x="share", y="name", color="method", barmode="group", orientation="h",
                 labels={"share": "доля важности", "name": "", "method": ""},
                 category_orders={"name": [fname(f) for f in top_f]})
    fig.update_layout(height=520, xaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Меняется ли логика модели летом и зимой?")
        per = q("select feature, period, share from explain_global where period != 'все данные'")
        tp = per.groupby("feature").share.max().nlargest(10).index
        per = per[per.feature.isin(tp)].assign(name=lambda x: x.feature.map(fname))
        fig = px.bar(per, x="share", y="name", color="period", barmode="group", orientation="h",
                     labels={"share": "доля важности (SHAP)", "name": "", "period": ""},
                     color_discrete_sequence=["#f28e2b", "#4e79a7"])
        fig.update_layout(height=460, xaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Как прогноз зависит от значения признака?")
        numeric = [c for c in cols if c != "area_num"]
        feat = st.selectbox("Признак", numeric, index=numeric.index("temperature_2m_mean")
                            if "temperature_2m_mean" in numeric else 0, format_func=fname)
        recent = feats[feats.date > feats.date.max() - pd.Timedelta(days=365)].dropna(subset=["target"])
        sample = recent.sample(min(2000, len(recent)), random_state=CFG["project"]["seed"])
        pdp, ice = partial_dependence(model, sample, cols, feat, n_ice=25, seed=CFG["project"]["seed"])
        fig = go.Figure()
        for _, line in ice.groupby("row"):
            fig.add_scatter(x=line.x, y=line.rel, mode="lines", line=dict(color="rgba(78,121,167,0.18)", width=1),
                            showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=pdp.x, y=pdp.rel_mean, mode="lines+markers", name="в среднем (PDP)",
                        line=dict(color="#e15759", width=3))
        fig.update_layout(height=430, xaxis_title=fname(feat), yaxis_title="прогноз относительно типичного значения",
                          yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
        st.caption("Как меняется прогноз, если менять только этот признак, а остальные оставить как есть. "
                   "100% — прогноз при типичном (медианном) значении. Тонкие линии — отдельные районы и дни (ICE), "
                   "красная — среднее (PDP).")


# ---------------------------------------------------------------- 5. мониторинг
elif page == "Мониторинг и версии":
    st.title("Не испортилась ли модель и какая версия работает?")
    runs = q("select * from monitoring_runs order by run_ts")
    prod, _, _ = production_model()
    if runs.empty:
        st.info("Мониторинг ещё не запускался.")
        st.stop()
    normal = runs[runs.scenario == "штатный"]
    last = (normal if not normal.empty else runs).iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("В эксплуатации", f"v{prod['version']}", f"данные до {pd.Timestamp(prod['train_end']):%d.%m.%Y}",
              delta_color="off")
    # метрики — из последней штатной проверки, где были новые фактические данные
    measured = normal[normal.live_wape.notna()] if not normal.empty else normal
    if not measured.empty:
        m = measured.iloc[-1]
        thr = m.valid_wape * CFG["monitoring"]["wape_degradation"]
        when = f"{pd.Timestamp(m.window_start):%d.%m}–{pd.Timestamp(m.window_end):%d.%m}, v{int(m.model_version)}"
        c2.metric("WAPE на свежих данных", f"{m.live_wape:.1%}", f"порог {thr:.1%} · {when}", delta_color="off")
        c3.metric("Признаков с дрейфом", f"{m.drift_share:.0%}",
                  f"порог {CFG['monitoring']['drift_share_threshold']:.0%} · {when}", delta_color="off")
    c4.metric("Последнее решение", "", None)
    c4.markdown(f"**{last.decision}**")

    st.subheader("Как менялась точность в эксплуатации?")
    lp = q("select model_version, date, y_true, y_pred from live_predictions")
    if not lp.empty:
        lp["week"] = pd.to_datetime(lp.date).dt.to_period("W").dt.start_time
        w = lp.assign(e=(lp.y_true - lp.y_pred).abs()).groupby(["model_version", "week"]).agg(
            e=("e", "sum"), y=("y_true", "sum")).reset_index()
        w["wape"] = w.e / w.y
        fig = px.line(w, x="week", y="wape", color=w.model_version.map(lambda v: f"v{v}"), markers=True,
                      labels={"wape": "WAPE за неделю", "week": "", "color": "версия"})
        fig.add_hline(y=prod["valid_wape"] * CFG["monitoring"]["wape_degradation"], line_dash="dash",
                      annotation_text="порог деградации", line_color="#e15759")
        fig.update_layout(height=320, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Что даёт мониторинг на истории? (модель без переобучения против модели с правилами)")
    rp = q("select * from monitoring_replay order by month")
    if not rp.empty:
        fig = go.Figure()
        fig.add_scatter(x=rp.month, y=rp.wape_static, name="без переобучения", line=dict(color="#9e9e9e", width=2))
        fig.add_scatter(x=rp.month, y=rp.wape_monitored, name="с мониторингом", line=dict(color="#4e79a7", width=2.5))
        r = rp[rp.retrained]
        fig.add_scatter(x=r.month, y=r.wape_monitored, mode="markers", name="переобучение",
                        marker=dict(symbol="star", size=14, color="#e15759"), text=r.triggers)
        fig.update_layout(height=360, yaxis_tickformat=".0%", yaxis_title="WAPE за месяц",
                          margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Средний WAPE: без переобучения {rp.wape_static.mean():.1%}, с мониторингом "
                   f"{rp.wape_monitored.mean():.1%}; переобучений: {int(rp.retrained.sum())}.")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.subheader("Какие входные данные изменились?")
        with_drift = q("select distinct run_id from monitoring_drift").run_id.tolist()
        drift_runs = runs[runs.run_id.isin(with_drift)]
        if drift_runs.empty:
            st.info("Дрейф ещё не считался: нет фактических данных после конца обучения модели.")
            drift_runs = runs.iloc[:0]
        scen = st.selectbox("Запуск мониторинга", drift_runs.run_id[::-1].tolist(),
                            format_func=lambda r: f"{runs.set_index('run_id').loc[r, 'run_ts']:%d.%m %H:%M} · "
                                                  f"{runs.set_index('run_id').loc[r, 'scenario']}")
        dr = q("select * from monitoring_drift where run_id = ?", (scen,)) if scen else pd.DataFrame()
        if not dr.empty:
            dr = dr.assign(name=dr.feature.map(fname)).sort_values("psi")
            fig = px.bar(dr, x="psi", y="name", orientation="h", color="drift",
                         color_discrete_map={True: "#e15759", False: "#76b7b2"},
                         labels={"psi": "PSI", "name": "", "drift": "дрейф"})
            fig.add_vline(x=CFG["monitoring"]["psi_threshold"], line_dash="dash")
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
            st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Какие решения принимала система?")
        h = runs[["run_ts", "scenario", "model_version", "live_wape", "drift_share", "decision"]].iloc[::-1].copy()
        h.columns = ["Время", "Сценарий", "Версия", "WAPE", "Доля дрейфа", "Решение"]
        st.dataframe(h.style.format({"WAPE": "{:.1%}", "Доля дрейфа": "{:.0%}"}), hide_index=True,
                     width="stretch", height=380)
    st.subheader("Реестр версий моделей")
    reg = q("""select version, model, status, train_end, valid_wape, promoted_at, note, features, spec
               from model_registry order by version""")
    reg["признаков"] = reg.features.map(lambda f: len(json.loads(f)))
    reg = reg.drop(columns=["features"])
    st.dataframe(reg.style.format({"valid_wape": "{:.1%}"}), hide_index=True, width="stretch")
    st.caption("Откат к предыдущей версии: `python -m src.monitor rollback`. "
               "Проверка реакции на сбой данных: `python -m src.monitor run --fault temperature`.")


# ---------------------------------------------------------------- 6. эксперименты
elif page == "Эксперименты":
    st.title("Какие конфигурации пробовали и какая лучше?")
    ex = q("select * from experiments order by created_at")
    studies = q("select * from experiment_studies order by created_at desc")
    if ex.empty:
        st.info("Подбор ещё не запускался: `python -m src.experiments search`.")
        st.stop()
    s = studies.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Экспериментов в журнале", len(ex))
    c2.metric("Лучший на CV", f"{s.best_cv_wape:.1%}", s.best_exp_id, delta_color="off")
    c3.metric("Лучший на отложенной выборке", f"{s.holdout_wape:.1%}", "не участвовала в подборе", delta_color="off")
    fig = px.scatter(ex.reset_index(), x="index", y="cv_wape", color="model", symbol="model",
                     hover_data=["exp_id", "n_features"], color_discrete_map=COLORS,
                     labels={"index": "номер эксперимента", "cv_wape": "WAPE (CV)", "model": ""})
    fig.update_layout(height=360, yaxis_tickformat=".1%", margin=dict(l=0, r=0, t=10, b=0))
    st.subheader("Как шёл автоматический подбор?")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Сравнение экспериментов по окнам валидации")
    pick = st.multiselect("Эксперименты", ex.exp_id.tolist(), default=ex.nsmallest(3, "cv_wape").exp_id.tolist())
    rows = []
    for _, r in ex[ex.exp_id.isin(pick)].iterrows():
        for i, f in enumerate(json.loads(r.folds), 1):
            rows.append({"exp_id": r.exp_id, "окно": i, "wape": f["wape"]})
    if rows:
        fig = px.line(pd.DataFrame(rows), x="окно", y="wape", color="exp_id", markers=True,
                      labels={"wape": "WAPE", "exp_id": ""})
        fig.update_xaxes(dtick=1)
        fig.update_layout(height=320, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    t = ex[["exp_id", "model", "n_features", "cv_wape", "cv_mae", "data_hash", "seed", "spec"]].sort_values("cv_wape")
    st.dataframe(t.style.format({"cv_wape": "{:.2%}", "cv_mae": "{:.1f}"}), hide_index=True, width="stretch")
    st.caption("Воспроизвести любой эксперимент: `python -m src.experiments reproduce <exp_id>`.")


# ---------------------------------------------------------------- 7. данные
elif page == "Данные и загрузки":
    st.title("Свежие ли данные и прошли ли проверки?")
    pr = q("select * from pipeline_runs order by started_at desc limit 10")
    if not pr.empty:
        c1, c2 = st.columns(2)
        c1.metric("Последний запуск пайплайна", f"{pr.started_at.iloc[0]:%d.%m.%Y %H:%M}", pr.status.iloc[0],
                  delta_color="off")
        c2.metric("Фактические данные по", f"{last_date:%d.%m.%Y}")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Все ли источники загрузились?")
        ll = q("""select source, status, count(*) as runs, sum(rows_loaded)::bigint as rows_loaded,
                  max(started_at) as last_run from load_log group by all order by source, status""")
        st.dataframe(ll, hide_index=True, width="stretch")
    with c2:
        st.subheader("Прошли ли данные проверки качества?")
        dq = q("""select layer, check_name, value, threshold, passed from dq_report
                  where checked_at = (select max(checked_at) from dq_report)""")
        st.dataframe(dq.style.format({"value": "{:.4f}"}), hide_index=True, width="stretch")
    st.subheader("Где сейчас пустые станции? (GBFS, последний снимок)")
    gb = q("""with s as (select * from gbfs_status where snapshot_ts = (select max(snapshot_ts) from gbfs_status))
              select pa.area_num, a.name as area_name, count(*) as stations,
                     avg(case when s.num_bikes_available = 0 then 1 else 0 end) as share_empty,
                     max(s.snapshot_ts) as ts
              from s join stations st using (station_id)
              join point_area pa on pa.lat = round(st.lat, 3) and pa.lng = round(st.lng, 3)
              join areas a on a.area_num = pa.area_num group by all""")
    if not gb.empty:
        st.caption(f"Снимок {gb.ts.max():%d.%m.%Y %H:%M} UTC; станций: {gb.stations.sum():,}".replace(",", " "))
        fig = area_map(gb.assign(share_pct=gb.share_empty * 100), "share_pct", "Доля станций без велосипедов, %",
                       log_scale=False, scale="Reds")
        st.plotly_chart(fig, width="stretch")
    st.subheader("История запусков пайплайна")
    if not pr.empty:
        st.dataframe(pr, hide_index=True, width="stretch")
