"""Интерпретируемость модели.

python -m src.explain global                          # важность признаков (SHAP), лето против зимы, зависимости
python -m src.explain local --area 8 --date 2026-10-15  # объяснение одного прогноза: вклад каждого признака

Вклады считаются как SHAP-значения встроенным в LightGBM алгоритмом TreeSHAP (pred_contrib=True).
При пуассоновской/твиди-функции потерь модель работает в логарифмической шкале, поэтому вклад признака
показывается как множитель: прогноз = базовый уровень × множитель_1 × множитель_2 × …
Важность признаков — тремя независимыми способами для одной модели: SHAP, gain LightGBM, перестановочная.
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd

from src import registry
from src.config import load_config
from src.db import connect
from src.features import complete_rows
from src.production import all_features, ensure_production
from src.train import save_table

log = logging.getLogger(__name__)
PERIODS = {"лето (июнь–август)": (6, 7, 8), "зима (декабрь–февраль)": (12, 1, 2)}
PDP_FEATURES = ["temperature_2m_mean", "precipitation_sum", "lag_1", "dow"]


def is_log_link(model) -> bool:
    return getattr(model, "objective", None) in ("poisson", "tweedie")


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP-вклады признаков (в шкале модели) и базовое значение в столбце __base__."""
    if not hasattr(model, "booster_"):
        raise ValueError("пошаговое объяснение реализовано для LightGBM")
    raw = model.predict(X, pred_contrib=True)
    return pd.DataFrame(raw, columns=[*X.columns, "__base__"], index=X.index)


def explain_one(model, cols: list[str], row: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Таблица вкладов для одной строки: признак, значение, вклад, множитель (или +поездок)."""
    c = contributions(model, row[cols]).iloc[0]
    base, contrib = c["__base__"], c.drop("__base__")
    log_link = is_log_link(model)
    pred = float(np.exp(base + contrib.sum())) if log_link else float(base + contrib.sum())
    base_val = float(np.exp(base)) if log_link else float(base)
    df = pd.DataFrame({"feature": cols, "value": [row.iloc[0][f] for f in cols], "contribution": contrib.values})
    df["effect"] = np.exp(df.contribution) if log_link else df.contribution
    df["effect_text"] = [(f"×{e:.2f} ({(e - 1) * 100:+.0f}%)" if log_link else f"{e:+.0f} поездок")
                         for e in df.effect]
    df = df.reindex(df.contribution.abs().sort_values(ascending=False).index)
    return df, base_val, pred


def partial_dependence(model, X: pd.DataFrame, cols: list[str], feature: str, n_grid: int = 20,
                       n_ice: int = 0, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Средний прогноз при подстановке значения признака всем строкам выборки (PDP) и линии ICE."""
    values = X[feature].astype(float)
    grid = np.unique(values) if values.nunique() <= n_grid else np.unique(np.quantile(values, np.linspace(0.02, 0.98, n_grid)))
    ice_idx = X.sample(min(n_ice, len(X)), random_state=seed).index if n_ice else []
    pdp, ice, preds = [], [], []
    for g in grid:
        Xg = X[cols].copy()
        Xg[feature] = g
        preds.append(np.clip(model.predict(Xg), 0, None))
    preds = np.array(preds)                       # grid × строки
    ref = int(np.argmin(np.abs(grid - np.median(values))))  # опорная точка — типичное значение признака
    rel = preds / np.clip(preds[ref], 1e-9, None)  # центрированные ICE: прогноз / прогноз при типичном значении
    for k, g in enumerate(grid):
        pdp.append({"feature": feature, "x": float(g), "y_mean": float(preds[k].mean()),
                    "rel_mean": float(preds[k].mean() / preds[ref].mean())})
        for i in ice_idx:
            j = X.index.get_loc(i)
            ice.append({"feature": feature, "row": int(i), "x": float(g), "y": float(preds[k, j]),
                        "rel": float(rel[k, j])})
    return pd.DataFrame(pdp), pd.DataFrame(ice)


def global_explanations(cfg: dict) -> None:
    con = connect(cfg)
    prod = ensure_production(con, cfg)
    model, cols = registry.load_model(prod), json.loads(prod["features"])
    feats = complete_rows(all_features(con, cfg), cfg)
    train = feats[feats.date <= pd.Timestamp(prod["train_end"])]
    seed = cfg["project"]["seed"]
    rows = []
    for period, months in {"все данные": tuple(range(1, 13)), **PERIODS}.items():
        part = train[train.date.dt.month.isin(months)]
        part = part.sample(min(4000, len(part)), random_state=seed)
        imp = contributions(model, part[cols]).drop(columns="__base__").abs().mean()
        for f, v in imp.items():
            rows.append({"version": int(prod["version"]), "period": period, "feature": f,
                         "mean_abs_shap": float(v), "share": float(v / imp.sum())})
    con.execute("drop table if exists explain_global")
    save_table(con, "explain_global", pd.DataFrame(rows))

    # важность тремя независимыми способами для одной и той же модели (последние 90 дней обучающих данных)
    from sklearn.inspection import permutation_importance
    from src.models import predict
    from src.train import metrics
    last = train[train.date > train.date.max() - pd.Timedelta(days=90)]
    last = last.sample(min(5000, len(last)), random_state=seed)
    shap_imp = contributions(model, last[cols]).drop(columns="__base__").abs().mean()
    imp = {"SHAP (средний |вклад|)": shap_imp}
    if hasattr(model, "booster_"):
        imp["Gain LightGBM"] = pd.Series(model.booster_.feature_importance("gain"), index=cols)
    perm = permutation_importance(model, last[cols], last.target, n_repeats=3, random_state=seed,
                                  scoring=lambda est, X, y: -metrics(y.to_numpy(), predict(est, X))["wape"])
    imp["Перестановочная (рост WAPE)"] = pd.Series(perm.importances_mean, index=cols).clip(lower=0)
    imp_rows = [{"version": int(prod["version"]), "method": m, "feature": f, "value": float(v),
                 "share": float(v / sr.sum()) if sr.sum() else 0.0}
                for m, sr in imp.items() for f, v in sr.items()]
    con.execute("drop table if exists explain_importance")
    save_table(con, "explain_importance", pd.DataFrame(imp_rows))

    recent = train[train.date > train.date.max() - pd.Timedelta(days=365)]
    sample = recent.sample(min(1500, len(recent)), random_state=seed)
    pdps, ices = [], []
    for f in [f for f in PDP_FEATURES if f in cols]:
        pdp, ice = partial_dependence(model, sample, cols, f, n_ice=30, seed=seed)
        pdps.append(pdp)
        ices.append(ice)
    con.execute("drop table if exists explain_pdp")
    con.execute("drop table if exists explain_ice")
    save_table(con, "explain_pdp", pd.concat(pdps).assign(version=int(prod["version"])))
    save_table(con, "explain_ice", pd.concat(ices).assign(version=int(prod["version"])))

    g = pd.DataFrame(rows).pivot(index="feature", columns="period", values="share")
    log.info("Доля важности (SHAP) v%d, топ-10:\n%s", prod["version"],
             g.sort_values("все данные", ascending=False).head(10).round(3).to_string())
    con.close()


def local(cfg: dict, area: int, date: str) -> None:
    con = connect(cfg)
    prod = ensure_production(con, cfg)
    model, cols = registry.load_model(prod), json.loads(prod["features"])
    feats = all_features(con, cfg)
    name = con.execute("select name from areas where area_num = ?", [area]).fetchone()
    con.close()
    row = feats[(feats.date == pd.Timestamp(date)) & (feats.area_num.astype(int) == area)]
    if row.empty:
        raise SystemExit(f"нет данных для района {area} на {date}")
    table, base, pred = explain_one(model, cols, row)
    fact = row.iloc[0]["target"]
    print(f"Район {area} ({name[0] if name else '?'}), {date}, модель v{prod['version']}")
    print(f"Базовый уровень модели: {base:.0f} поездок → прогноз {pred:.0f}"
          + (f", факт {fact:.0f}" if pd.notna(fact) else ""))
    print(table.head(12)[["feature", "value", "effect_text"]].to_string(index=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("global")
    loc = sub.add_parser("local")
    loc.add_argument("--area", type=int, required=True)
    loc.add_argument("--date", required=True)
    args = parser.parse_args()
    cfg = load_config()
    if args.cmd == "global":
        global_explanations(cfg)
    else:
        local(cfg, args.area, args.date)


if __name__ == "__main__":
    main()
