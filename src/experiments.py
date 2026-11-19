"""Автоматизированный подбор моделей и журнал экспериментов.

python -m src.experiments search              # подбор (Optuna, TPE) + проверка лучшей конфигурации на отложенной выборке
python -m src.experiments reproduce <exp_id>  # воспроизвести эксперимент из журнала по идентификатору
python -m src.experiments list                # журнал экспериментов

Что подбирается: класс модели (LightGBM / Ridge), гиперпараметры и состав групп признаков.
Критерий — средний WAPE по тем же окнам кросс-валидации, что и в src.train.
Отложенная выборка в подборе не участвует: на ней один раз проверяется только лучшая конфигурация.
Каждая попытка пишется в таблицу experiments: конфигурация, версия данных (хеш), seed, метрики по окнам.
"""
import argparse
import json
import logging
import subprocess
from datetime import datetime

import numpy as np
import optuna
import pandas as pd

from src.config import ROOT, load_config
from src.db import connect
from src.features import feature_groups
from src.models import make_model, predict
from src.train import cv_windows, metrics, research_dataset, save_table, split_dev_holdout

log = logging.getLogger(__name__)


def code_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "no-git"
    except (OSError, subprocess.SubprocessError):
        return "no-git"


def spec_features(spec: dict, cfg: dict) -> list[str]:
    groups = feature_groups(cfg)
    return [c for g in spec["groups"] for c in groups[g]]


def evaluate_cv(spec: dict, cfg: dict, dev: pd.DataFrame) -> dict:
    cols = spec_features(spec, cfg)
    folds = []
    for start, end in cv_windows(cfg):
        train, valid = dev[dev.date < start], dev[(dev.date >= start) & (dev.date <= end)]
        model = make_model(spec, cfg, cols).fit(train[cols], train.target)
        folds.append(metrics(valid.target.to_numpy(), predict(model, valid[cols])))
    return {"cv_wape": float(np.mean([f["wape"] for f in folds])),
            "cv_mae": float(np.mean([f["mae"] for f in folds])),
            "cv_rmse": float(np.mean([f["rmse"] for f in folds])),
            "folds": folds}


def suggest_spec(trial: optuna.Trial, cfg: dict) -> dict:
    e = cfg["experiments"]
    model = trial.suggest_categorical("model", e["models"])
    groups = [g for g in feature_groups(cfg) if g not in e["optional_groups"]]
    groups += [g for g in e["optional_groups"] if trial.suggest_categorical(f"use_{g}", [True, False])]
    if not any(g in groups for g in ("lags", "rolling")):
        groups.append("rolling")  # без истории спроса задача не имеет смысла
    if model == "ridge":
        params = {"alpha": trial.suggest_float("alpha", 0.01, 100, log=True)}
    else:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "objective": trial.suggest_categorical("objective", ["poisson", "tweedie", "regression"]),
        }
    order = list(feature_groups(cfg))
    return {"model": model, "params": params, "groups": sorted(groups, key=order.index)}


def search(cfg: dict) -> str:
    con = connect(cfg)
    feats, dhash = research_dataset(con, cfg)
    dev, hold = split_dev_holdout(feats, cfg)
    study_id = datetime.now().strftime("S%Y%m%d-%H%M%S")
    seed = cfg["project"]["seed"]
    rows = []

    def objective(trial: optuna.Trial) -> float:
        spec = suggest_spec(trial, cfg)
        res = evaluate_cv(spec, cfg, dev)
        exp_id = f"{study_id}-{trial.number:03d}"
        rows.append({"exp_id": exp_id, "study_id": study_id, "created_at": datetime.now(),
                     "model": spec["model"], "spec": json.dumps(spec), "n_features": len(spec_features(spec, cfg)),
                     "data_hash": dhash, "seed": seed, "code_version": code_version(),
                     "cv_wape": res["cv_wape"], "cv_mae": res["cv_mae"], "cv_rmse": res["cv_rmse"],
                     "folds": json.dumps(res["folds"])})
        log.info("%s %-8s WAPE=%.4f  %s", exp_id, spec["model"], res["cv_wape"], spec["params"])
        return res["cv_wape"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    # стартовая точка — конфигурация из config.yaml, чтобы подбор сравнивался с ручной настройкой
    study.enqueue_trial({"model": "lightgbm", **{f"use_{g}": True for g in cfg["experiments"]["optional_groups"]},
                         **{k: v for k, v in cfg["model"]["lightgbm"].items()
                            if k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                                     "colsample_bytree", "objective")}})
    study.optimize(objective, n_trials=cfg["experiments"]["n_trials"])
    journal = pd.DataFrame(rows)
    save_table(con, "experiments", journal)

    # проверка лучшей конфигурации на отложенной выборке, не участвовавшей в подборе
    best = journal.sort_values("cv_wape").iloc[0]
    spec = json.loads(best.spec)
    cols = spec_features(spec, cfg)
    model = make_model(spec, cfg, cols).fit(dev[cols], dev.target)
    hold_m = metrics(hold.target.to_numpy(), predict(model, hold[cols]))
    save_table(con, "experiment_studies", pd.DataFrame([{
        "study_id": study_id, "created_at": datetime.now(), "n_trials": len(journal),
        "best_exp_id": best.exp_id, "best_spec": best.spec, "best_cv_wape": best.cv_wape,
        "holdout_wape": hold_m["wape"], "holdout_mae": hold_m["mae"], "holdout_rmse": hold_m["rmse"],
        "data_hash": dhash}]))
    log.info("Лучший эксперимент %s: CV WAPE=%.4f, отложенная WAPE=%.4f\n%s",
             best.exp_id, best.cv_wape, hold_m["wape"], best.spec)
    con.close()
    return study_id


def best_spec(con) -> dict | None:
    """Конфигурация лучшей модели последнего подбора — используется для production-модели."""
    try:
        row = con.execute("select best_spec from experiment_studies order by created_at desc limit 1").fetchone()
    except Exception:
        return None
    return json.loads(row[0]) if row else None


def reproduce(cfg: dict, exp_id: str) -> bool:
    con = connect(cfg)
    row = con.execute("select * from experiments where exp_id = ?", [exp_id]).df()
    if row.empty:
        raise SystemExit(f"эксперимент {exp_id} не найден в журнале")
    row = row.iloc[0]
    feats, dhash = research_dataset(con, cfg)
    con.close()
    if dhash != row.data_hash:
        log.warning("версия данных отличается: в журнале %s, сейчас %s", row.data_hash, dhash)
    cfg = {**cfg, "project": {**cfg["project"], "seed": int(row.seed)}}
    dev, _ = split_dev_holdout(feats, cfg)
    res = evaluate_cv(json.loads(row.spec), cfg, dev)
    same = abs(res["cv_wape"] - row.cv_wape) < 1e-6
    print(f"Эксперимент {exp_id} ({row.model}), данные {row.data_hash}, seed {row.seed}")
    print(f"  в журнале:      WAPE={row.cv_wape:.6f}  MAE={row.cv_mae:.3f}  RMSE={row.cv_rmse:.3f}")
    print(f"  воспроизведено: WAPE={res['cv_wape']:.6f}  MAE={res['cv_mae']:.3f}  RMSE={res['cv_rmse']:.3f}")
    print("  результат совпадает" if same else "  ВНИМАНИЕ: результат отличается")
    return same


def show(cfg: dict) -> None:
    con = connect(cfg)
    df = con.execute("""
        select exp_id, model, n_features, round(cv_wape * 100, 2) as cv_wape_pct, data_hash
        from experiments order by cv_wape limit 15
    """).df()
    print(df.to_string(index=False))
    con.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("search")
    sub.add_parser("list")
    rep = sub.add_parser("reproduce")
    rep.add_argument("exp_id")
    args = parser.parse_args()
    cfg = load_config()
    if args.cmd == "search":
        search(cfg)
    elif args.cmd == "list":
        show(cfg)
    else:
        raise SystemExit(0 if reproduce(cfg, args.exp_id) else 1)


if __name__ == "__main__":
    main()
