"""Эксплуатация модели: обучение версии для реестра, прогноз на следующий день, прогнозы для мониторинга.

python -m src.production forecast   # прогноз на день после последних данных (production-версия)
python -m src.production retrain    # ручное переобучение на лучшей конфигурации подбора + прогноз
Признаки считаются той же функцией build_features, что и при обучении: к витрине добавляются строки
(район, дата прогноза) с пустым числом поездок и погодой на эту дату.
"""
import argparse
import json
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import registry
from src.config import load_config
from src.db import connect
from src.experiments import best_spec, spec_features
from src.features import build_features, complete_rows, feature_groups
from src.http_client import SourceUnavailable, get
from src.models import make_model, predict
from src.train import area_categories, data_hash, metrics

log = logging.getLogger(__name__)

TABLES = """
create table if not exists forecasts (
    created_at timestamp, forecast_date date, area_num integer, y_pred double, lo double, hi double,
    model_version integer, weather_source varchar
);
create table if not exists live_predictions (
    model_version integer, date date, area_num integer, y_true double, y_pred double
);
create table if not exists weather_forecast (
    date date primary key, fetched_at timestamp, payload varchar
);
"""


def init(con) -> None:
    con.execute(TABLES)
    registry.init(con)


def default_spec(con, cfg: dict) -> dict:
    """Лучшая конфигурация автоматического подбора, иначе LightGBM из config.yaml со всеми признаками."""
    return best_spec(con) or {"model": "lightgbm", "params": {}, "groups": list(feature_groups(cfg))}


def mart_until(con, end) -> pd.DataFrame:
    return con.execute("select * from daily_area where date <= ? order by area_num, date", [end]).df()


def all_features(con, cfg: dict, mart: pd.DataFrame | None = None) -> pd.DataFrame:
    mart = mart if mart is not None else con.execute("select * from daily_area order by area_num, date").df()
    return build_features(mart, cfg, area_categories(con))


def train_version(con, cfg: dict, spec: dict, train_end, note: str, status: str = "candidate") -> int:
    """Обучает версию на данных до train_end. Последние window_days дней сначала служат валидацией
    (метрики версии и интервалы прогноза), затем модель переобучается на всех данных до train_end."""
    train_end = pd.Timestamp(train_end)
    mart = mart_until(con, train_end)
    feats = complete_rows(all_features(con, cfg, mart), cfg)
    cols = spec_features(spec, cfg)
    valid_start = train_end - timedelta(days=cfg["monitoring"]["window_days"] - 1)
    fit, valid = feats[feats.date < valid_start], feats[feats.date >= valid_start]

    probe = make_model(spec, cfg, cols).fit(fit[cols], fit.target)
    p = predict(probe, valid[cols])
    m = metrics(valid.target.to_numpy(), p)
    model = make_model(spec, cfg, cols).fit(feats[cols], feats.target)

    version = registry.register(con, cfg, model, {
        "spec": spec, "features": cols, "train_start": feats.date.min(), "train_end": train_end,
        "data_hash": data_hash(mart), "valid_start": valid_start, "valid_end": train_end,
        "valid_wape": m["wape"], "valid_mae": m["mae"], "note": note}, status=status)
    resid = pd.DataFrame({"area_num": valid.area_num.astype(int).values, "resid": valid.target.to_numpy() - p})
    registry.save_intervals(con, version, resid)
    log.info("Обучена версия v%d (%s, данные до %s): WAPE на валидации %.3f",
             version, spec["model"], train_end.date(), m["wape"])
    return version


def ensure_production(con, cfg: dict) -> dict:
    """Если в реестре нет production-версии — обучает первую на исследовательском срезе данных."""
    init(con)
    row = registry.production(con)
    if row is None:
        v = train_version(con, cfg, default_spec(con, cfg), cfg["model"]["holdout_end"],
                          "первая версия: лучшая конфигурация подбора, данные до конца исследовательского среза")
        registry.promote(con, v, "первичный ввод в эксплуатацию")
        row = registry.production(con)
    return row


def backfill(con, cfg: dict, row: dict, start, end, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Прогнозы версии на сутки вперёд для каждого дня [start, end] — как если бы она работала ежедневно."""
    feats = feats if feats is not None else all_features(con, cfg)
    part = feats[(feats.date >= pd.Timestamp(start)) & (feats.date <= pd.Timestamp(end))].dropna(subset=["target"])
    cols = json.loads(row["features"])
    out = pd.DataFrame({"model_version": int(row["version"]), "date": part.date.values,
                        "area_num": part.area_num.astype(int).values, "y_true": part.target.values,
                        "y_pred": predict(registry.load_model(row), part[cols])})
    con.execute("delete from live_predictions where model_version = ? and date between ? and ?",
                [int(row["version"]), pd.Timestamp(start), pd.Timestamp(end)])
    con.register("lp_new", out)
    con.execute("insert into live_predictions select * from lp_new")
    con.unregister("lp_new")
    return out


def weather_for(con, cfg: dict, day: pd.Timestamp) -> tuple[dict, str]:
    """Погода на дату прогноза: архив, если уже есть; иначе прогноз Open-Meteo; при недоступности — норма."""
    w = cfg["weather"]["daily_vars"]
    row = con.execute(f"select {', '.join(w)} from weather_daily where date = ?", [day]).df()
    if not row.empty:
        return row.iloc[0].to_dict(), "архив Open-Meteo"
    try:
        resp = get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": cfg["weather"]["latitude"], "longitude": cfg["weather"]["longitude"],
            "daily": ",".join(w), "timezone": cfg["project"]["timezone"],
            "start_date": day.date().isoformat(), "end_date": day.date().isoformat()},
            timeout=cfg["http"]["timeout"], retries=cfg["http"]["retries"], backoff=cfg["http"]["backoff"])
        daily = resp.json()["daily"]
        values = {k: (daily[k][0] if daily.get(k) else None) for k in w}
        con.execute("insert or replace into weather_forecast values (?, ?, ?)",
                    [day, datetime.now(), json.dumps(values)])
        if all(v is not None for v in values.values()):
            return values, "прогноз Open-Meteo"
    except (SourceUnavailable, KeyError, ValueError) as exc:
        log.warning("прогноз погоды недоступен (%s), используется климатическая норма", exc)
    norm = con.execute(f"""
        select {', '.join(f'avg({c}) as {c}' for c in w)} from weather_daily
        where abs(dayofyear(date) - dayofyear(?::date)) <= 7
    """, [day]).df()
    return norm.iloc[0].to_dict(), "климатическая норма"


def forecast_next_day(con, cfg: dict, row: dict) -> pd.DataFrame:
    mart = con.execute("select * from daily_area order by area_num, date").df()
    day = pd.Timestamp(mart.date.max()) + timedelta(days=1)
    weather, source = weather_for(con, cfg, day)
    areas = con.execute("select area_num, name as area_name from areas").df()
    is_holiday = con.execute("select count(*) from holidays where date = ?", [day]).fetchone()[0] > 0
    mart["date"] = pd.to_datetime(mart["date"])
    new = areas.assign(date=day, n_trips=np.nan, n_member=np.nan, n_casual=np.nan, n_electric=np.nan,
                       n_stations=np.nan, median_duration_min=np.nan, is_holiday=is_holiday, **weather)
    feats = all_features(con, cfg, pd.concat([mart, new[mart.columns]], ignore_index=True))
    target = feats[feats.date == day]
    cols = json.loads(row["features"])
    y = predict(registry.load_model(row), target[cols])
    q = con.execute("select area_num, q10, q90 from model_intervals where version = ?",
                    [int(row["version"])]).df().set_index("area_num")
    area = target.area_num.astype(int).values
    out = pd.DataFrame({"created_at": datetime.now(), "forecast_date": day.date(), "area_num": area,
                        "y_pred": y,
                        "lo": np.clip(y + q.reindex(area)["q10"].fillna(0).values, 0, None),
                        "hi": y + q.reindex(area)["q90"].fillna(0).values,
                        "model_version": int(row["version"]), "weather_source": source})
    con.execute("delete from forecasts where forecast_date = ? and model_version = ?", [day, int(row["version"])])
    con.register("fc_new", out)
    con.execute("insert into forecasts select * from fc_new")
    con.unregister("fc_new")
    log.info("Прогноз на %s (v%d, погода: %s): %.0f поездок по городу",
             day.date(), row["version"], source, y.sum())
    return out


def retrain(con, cfg: dict) -> int:
    """Ручное переобучение: новая версия на лучшей конфигурации подбора и всех данных, вывод в эксплуатацию.
    Нужна, например, если первая версия была обучена до автоподбора."""
    last = con.execute("select max(date) from daily_area").fetchone()[0]
    v = train_version(con, cfg, default_spec(con, cfg), last, "ручное переобучение на лучшей конфигурации подбора")
    registry.promote(con, v, "ручной вывод в эксплуатацию")
    return v


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["forecast", "retrain"])
    args = parser.parse_args()
    cfg = load_config()
    con = connect(cfg)
    init(con)
    if args.cmd == "retrain":
        ensure_production(con, cfg)
        log.info("В эксплуатации v%d", retrain(con, cfg))
    forecast_next_day(con, cfg, registry.production(con))
    con.close()


if __name__ == "__main__":
    main()
