"""Мониторинг качества модели и переобучение.

python -m src.monitor run                       # проверка production-версии на свежих фактических данных
python -m src.monitor run --fault temperature   # то же, но со смоделированным сбоем входных данных (без записи в реестр)
python -m src.monitor replay                    # прогон по истории: модель без переобучения против модели с мониторингом
python -m src.monitor rollback                  # ручной откат к предыдущей версии

Правила (параметры — раздел monitoring в config.yaml):
  1. Качество: WAPE production-версии на последних window_days днях > wape_degradation × WAPE этой версии
     на её валидационном окне.
  2. Дрейф: доля контролируемых признаков с дрейфом (PSI > psi_threshold и p-value теста
     Колмогорова–Смирнова < ks_alpha) ≥ drift_share_threshold. Эталон — тот же
     календарный период годом раньше (спрос и погода сезонные: сравнение октября с летом показывало бы
     «дрейф» каждый месяц); если такого периода нет — последние reference_days дней обучающих данных.
  3. Аномалия входных данных: хотя бы один признак со значимым сдвигом и PSI ≥ critical_psi
     (такой сдвиг почти всегда означает сбой источника, а не изменение спроса).
  4. Возраст: с конца обучающих данных прошло ≥ max_model_age_days дней.
  Если сработало хотя бы одно правило — обучается версия-претендент.
Правило вывода в эксплуатацию (champion/challenger): претендент обучается на данных до начала последних
promotion_eval_days дней, обе версии прогнозируют эти дни (для обеих — данные, не участвовавшие в обучении);
претендент выводится, если его WAPE ниже текущего хотя бы на promotion_min_gain. Тогда он переобучается
на всех данных и регистрируется как production, текущая версия уходит в archived.
Правило отката: если на свежем окне текущая версия хуже предыдущей production-версии более чем на
rollback_tolerance, в эксплуатацию возвращается предыдущая.
"""
import argparse
import json
import logging
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import registry
from src.config import load_config
from src.db import connect
from src.experiments import spec_features
from src.features import complete_rows
from src.models import make_model, predict
from src.production import all_features, backfill, default_spec, ensure_production, init, train_version
from src.train import metrics, save_table

log = logging.getLogger(__name__)

FAULTS = {
    # сбой метеостанции: температура завышена на 15 °C, осадки не передаются
    "temperature": lambda df: df.assign(temperature_2m_mean=df.temperature_2m_mean + 15,
                                        temperature_2m_max=df.temperature_2m_max + 15,
                                        apparent_temperature_mean=df.apparent_temperature_mean + 15,
                                        precipitation_sum=0.0, precipitation_hours=0.0),
    # сбой выгрузки поездок: половина поездок не попала в данные
    "trips": lambda df: df.assign(**{c: df[c] * 0.5 for c in
                                     ("lag_1", "lag_2", "roll_mean_7", "roll_mean_28", "same_dow_mean_4w")}),
}


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index: сравнение распределений признака по квантильным корзинам эталона."""
    reference, current = reference.dropna(), current.dropna()
    if reference.empty or current.empty:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_table(cfg: dict, reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Дрейф признака = сдвиг и большой (PSI > psi_threshold), и статистически значимый: тест
    Колмогорова–Смирнова по дневным средним (p < ks_alpha). Одно PSI на окне в 28 дней шумит:
    погода одинакова для всех 77 районов, и фактически сравниваются ~30 значений с ~30."""
    m = cfg["monitoring"]
    rows = []
    for f in m["monitored_features"]:
        value = psi(reference[f].astype(float), current[f].astype(float))
        ref_d = reference.groupby("date")[f].mean().dropna()
        cur_d = current.groupby("date")[f].mean().dropna()
        p = float(ks_2samp(ref_d, cur_d).pvalue) if len(ref_d) > 2 and len(cur_d) > 2 else 1.0
        rows.append({"feature": f, "psi": value, "ks_pvalue": p,
                     "drift": bool(value > m["psi_threshold"] and p < m["ks_alpha"]),
                     "ref_mean": float(reference[f].mean()), "cur_mean": float(current[f].mean())})
    return pd.DataFrame(rows)


def reference_window(cfg: dict, feats: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                     train_end: pd.Timestamp) -> pd.DataFrame:
    """Эталон для дрейфа: тот же период годом раньше (в пределах обучающих данных модели)."""
    ly_start, ly_end = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    ref = feats[(feats.date >= ly_start) & (feats.date <= min(ly_end, train_end))]
    ref = complete_rows(ref, cfg)
    if len(ref) < 0.5 * len(feats[(feats.date >= start) & (feats.date <= end)]):
        ref = complete_rows(feats[(feats.date > train_end - timedelta(days=cfg["monitoring"]["reference_days"]))
                                  & (feats.date <= train_end)], cfg)
    return ref


def evaluate_rules(cfg: dict, live_wape: float, valid_wape: float, drift: pd.DataFrame, age_days: int) -> list[str]:
    m = cfg["monitoring"]
    triggers = []
    if live_wape > m["wape_degradation"] * valid_wape:
        triggers.append(f"качество: WAPE {live_wape:.1%} > {m['wape_degradation']}×{valid_wape:.1%}")
    share = drift["drift"].mean()
    if share >= m["drift_share_threshold"]:
        triggers.append(f"дрейф: {drift['drift'].sum()} из {len(drift)} признаков (PSI и KS-тест)")
    extreme = drift[drift["drift"] & (drift["psi"] >= m["critical_psi"])]
    if not extreme.empty:
        triggers.append("аномалия входных данных: " + ", ".join(
            f"{r.feature} (PSI {r.psi:.1f})" for r in extreme.itertuples()))
    if age_days >= m["max_model_age_days"]:
        triggers.append(f"возраст модели: {age_days} дн. ≥ {m['max_model_age_days']}")
    return triggers


def champion_challenger(con, cfg: dict, prod: dict, feats: pd.DataFrame, last_date: pd.Timestamp) -> dict:
    m = cfg["monitoring"]
    eval_start = last_date - timedelta(days=m["promotion_eval_days"] - 1)
    spec = default_spec(con, cfg)
    cols = spec_features(spec, cfg)
    train = complete_rows(feats[feats.date < eval_start].dropna(subset=["target"]), cfg)
    evald = feats[(feats.date >= eval_start) & (feats.date <= last_date)].dropna(subset=["target"])
    challenger = make_model(spec, cfg, cols).fit(train[cols], train.target)
    ch = metrics(evald.target.to_numpy(), predict(challenger, evald[cols]))["wape"]
    champion = registry.load_model(prod)
    cp = metrics(evald.target.to_numpy(), predict(champion, evald[json.loads(prod["features"])]))["wape"]
    return {"spec": spec, "eval_start": eval_start, "challenger_wape": ch, "champion_wape": cp,
            "promote": ch <= cp * (1 - m["promotion_min_gain"])}


def run(cfg: dict, fault: str | None = None) -> dict:
    con = connect(cfg)
    init(con)
    m = cfg["monitoring"]
    prod = ensure_production(con, cfg)
    last_date = pd.Timestamp(con.execute("select max(date) from daily_area").fetchall()[0][0])
    train_end = pd.Timestamp(prod["train_end"])
    run_id = uuid.uuid4().hex[:10]
    rec = {"run_id": run_id, "run_ts": datetime.now(), "model_version": int(prod["version"]),
           "scenario": fault or "штатный", "window_start": None, "window_end": last_date,
           "live_wape": None, "valid_wape": float(prod["valid_wape"]), "drift_share": None,
           "age_days": int((last_date - train_end).days), "triggers": "", "decision": "", "new_version": None,
           "challenger_wape": None, "champion_wape": None}

    if last_date <= train_end:
        rec["decision"] = "нет новых фактических данных после конца обучения"
        save_table(con, "monitoring_runs", pd.DataFrame([rec]))
        log.info(rec["decision"])
        con.close()
        return rec

    window_start = max(train_end + timedelta(days=1), last_date - timedelta(days=m["window_days"] - 1))
    rec["window_start"] = window_start
    feats = all_features(con, cfg)
    cols = json.loads(prod["features"])
    current = feats[(feats.date >= window_start) & (feats.date <= last_date)].dropna(subset=["target"])
    reference = reference_window(cfg, feats, window_start, last_date, train_end)
    if fault:
        current = FAULTS[fault](current)
        live = predict(registry.load_model(prod), current[cols])
    else:
        live = backfill(con, cfg, prod, window_start, last_date, feats)["y_pred"].to_numpy()
    rec["live_wape"] = metrics(current.target.to_numpy(), live)["wape"]

    drift = drift_table(cfg, reference, current)
    rec["drift_share"] = float(drift["drift"].mean())
    save_table(con, "monitoring_drift", drift.assign(run_id=run_id, run_ts=rec["run_ts"]))
    triggers = evaluate_rules(cfg, rec["live_wape"], rec["valid_wape"], drift, rec["age_days"])
    rec["triggers"] = "; ".join(triggers)
    log.info("v%d на %s — %s: WAPE %.1f%% (валидация %.1f%%), дрейф %.0f%% признаков, возраст %d дн.",
             prod["version"], window_start.date(), last_date.date(), rec["live_wape"] * 100,
             rec["valid_wape"] * 100, rec["drift_share"] * 100, rec["age_days"])

    prev = registry.previous_production(con)
    if fault:
        rec["decision"] = ("тревога: сработали правила (" + rec["triggers"] + "); сценарий сбоя — реестр не меняется"
                           if triggers else "правила не сработали")
    elif prev is not None:
        prev_live = backfill(con, cfg, prev, window_start, last_date, feats)["y_pred"].to_numpy()
        prev_wape = metrics(current.target.to_numpy(), prev_live)["wape"]
        if rec["live_wape"] > prev_wape * (1 + m["rollback_tolerance"]):
            v = registry.rollback(con, f"WAPE {rec['live_wape']:.1%} хуже предыдущей версии ({prev_wape:.1%})")
            rec["decision"], rec["new_version"] = f"откат к v{v}", v
    if not rec["decision"]:
        if not triggers:
            rec["decision"] = "модель в норме, переобучение не требуется"
        else:
            cc = champion_challenger(con, cfg, prod, feats, last_date)
            rec["challenger_wape"], rec["champion_wape"] = cc["challenger_wape"], cc["champion_wape"]
            if cc["promote"]:
                v = train_version(con, cfg, cc["spec"], last_date,
                                  f"переобучение по правилам: {rec['triggers']}", status="candidate")
                registry.promote(con, v, f"претендент лучше на окне с {cc['eval_start'].date()}: "
                                         f"WAPE {cc['challenger_wape']:.1%} против {cc['champion_wape']:.1%}")
                rec["decision"], rec["new_version"] = f"переобучение, в эксплуатацию выведена v{v}", v
            else:
                v = train_version(con, cfg, cc["spec"], last_date, "претендент", status="candidate")
                registry.reject(con, v, f"не лучше текущей: WAPE {cc['challenger_wape']:.1%} "
                                        f"против {cc['champion_wape']:.1%}")
                rec["decision"], rec["new_version"] = f"претендент v{v} отклонён, остаётся v{prod['version']}", v
    log.info("Решение: %s", rec["decision"])
    save_table(con, "monitoring_runs", pd.DataFrame([rec]))
    con.close()
    return rec


def replay(cfg: dict, start: str = "2025-03-31") -> pd.DataFrame:
    """Демонстрация на истории. Две стратегии с одной стартовой моделью (данные до start):
    «без переобучения» — модель не меняется; «с мониторингом» — каждый месяц проверяются правила,
    при срабатывании модель переобучается на всех данных до конца месяца."""
    con = connect(cfg)
    init(con)
    m = cfg["monitoring"]
    feats = all_features(con, cfg)
    last = feats.dropna(subset=["target"]).date.max()
    spec = default_spec(con, cfg)
    cols = spec_features(spec, cfg)

    def fit(end):
        part = complete_rows(feats[feats.date <= end].dropna(subset=["target"]), cfg)
        valid_start = end - timedelta(days=m["window_days"] - 1)
        probe = make_model(spec, cfg, cols).fit(part.loc[part.date < valid_start, cols],
                                                 part.loc[part.date < valid_start, "target"])
        v = part[part.date >= valid_start]
        return make_model(spec, cfg, cols).fit(part[cols], part.target), \
            metrics(v.target.to_numpy(), predict(probe, v[cols]))["wape"]

    start = pd.Timestamp(start)
    static, static_valid = fit(start)
    live, live_valid, live_end = static, static_valid, start
    rows = []
    for month_end in pd.date_range(start + pd.offsets.MonthEnd(1), last, freq="ME"):
        month = feats[(feats.date > month_end - pd.offsets.MonthEnd(1)) & (feats.date <= month_end)].dropna(subset=["target"])
        y = month.target.to_numpy()
        w_static = metrics(y, predict(static, month[cols]))["wape"]
        w_live = metrics(y, predict(live, month[cols]))["wape"]
        reference = reference_window(cfg, feats, month.date.min(), month_end, live_end)
        drift = drift_table(cfg, reference, month)
        triggers = evaluate_rules(cfg, w_live, live_valid, drift, int((month_end - live_end).days))
        rows.append({"month": month_end.date(), "wape_static": w_static, "wape_monitored": w_live,
                     "model_train_end": live_end.date(), "valid_wape": live_valid,
                     "drift_share": float(drift["drift"].mean()), "triggers": "; ".join(triggers),
                     "retrained": bool(triggers)})
        log.info("%s: без переобучения %.1f%%, с мониторингом %.1f%%%s", month_end.strftime("%Y-%m"),
                 w_static * 100, w_live * 100, f"  → переобучение ({'; '.join(triggers)})" if triggers else "")
        if triggers:
            live, live_valid = fit(month_end)
            live_end = month_end
    out = pd.DataFrame(rows)
    con.execute("drop table if exists monitoring_replay")
    save_table(con, "monitoring_replay", out)
    log.info("Средний WAPE: без переобучения %.1f%%, с мониторингом %.1f%%, переобучений: %d",
             out.wape_static.mean() * 100, out.wape_monitored.mean() * 100, out.retrained.sum())
    con.close()
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--fault", choices=list(FAULTS))
    sub.add_parser("replay")
    sub.add_parser("rollback")
    args = parser.parse_args()
    cfg = load_config()
    if args.cmd == "run":
        run(cfg, args.fault)
    elif args.cmd == "replay":
        replay(cfg)
    else:
        con = connect(cfg)
        v = registry.rollback(con, "ручной откат")
        print(f"в эксплуатации v{v}" if v else "откатываться не к чему")
        con.close()


if __name__ == "__main__":
    main()
