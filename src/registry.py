"""Реестр версий моделей.

Для каждой версии хранится: класс модели и гиперпараметры, состав признаков, период обучающих данных,
хеш версии данных, метрики на валидационном окне, файл модели и статус:
  production — используется для прогноза (ровно одна версия);
  archived   — была в эксплуатации раньше, к ней можно откатиться;
  candidate  — обучена и ждёт решения;
  rejected   — не прошла правило вывода в эксплуатацию или была откачена.
Все изменения статусов пишутся в registry_events.
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from src.config import ROOT

SCHEMA = """
create table if not exists model_registry (
    version     integer primary key,
    created_at  timestamp,
    model       varchar,
    spec        varchar,
    features    varchar,
    train_start date,
    train_end   date,
    data_hash   varchar,
    valid_start date,
    valid_end   date,
    valid_wape  double,
    valid_mae   double,
    status      varchar,
    promoted_at timestamp,
    path        varchar,
    note        varchar
);
create table if not exists registry_events (
    ts      timestamp,
    event   varchar,
    version integer,
    note    varchar
);
create table if not exists model_intervals (
    version  integer,
    area_num integer,
    q10      double,
    q90      double
);
"""


def init(con) -> None:
    con.execute(SCHEMA)


def _event(con, event: str, version: int, note: str) -> None:
    con.execute("insert into registry_events values (?, ?, ?, ?)", [datetime.now(), event, version, note])


def register(con, cfg: dict, model, info: dict, status: str = "candidate") -> int:
    init(con)
    version = con.execute("select coalesce(max(version), 0) + 1 from model_registry").fetchone()[0]
    model_dir = Path(cfg["paths"]["data_dir"]) / "registry"
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"v{version:03d}_{info['spec']['model']}.joblib"
    joblib.dump(model, path)
    con.execute("insert into model_registry values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
        version, datetime.now(), info["spec"]["model"], json.dumps(info["spec"]), json.dumps(info["features"]),
        info["train_start"], info["train_end"], info["data_hash"], info["valid_start"], info["valid_end"],
        info["valid_wape"], info["valid_mae"], status, None, _rel(path), info.get("note")])
    _event(con, "register", version, info.get("note") or "")
    return version


def _rel(path: Path) -> str:
    """Путь к файлу модели относительно корня проекта (переносимость между компьютерами)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def get(con, version: int) -> dict | None:
    init(con)
    df = con.execute("select * from model_registry where version = ?", [version]).df()
    return df.iloc[0].to_dict() if not df.empty else None


def production(con) -> dict | None:
    init(con)
    df = con.execute("select * from model_registry where status = 'production'").df()
    return df.iloc[0].to_dict() if not df.empty else None


def previous_production(con) -> dict | None:
    """Последняя версия, бывшая в эксплуатации до текущей, — кандидат для отката."""
    init(con)
    df = con.execute("""
        select * from model_registry where status = 'archived' and promoted_at is not null
        order by promoted_at desc limit 1
    """).df()
    return df.iloc[0].to_dict() if not df.empty else None


def load_model(row: dict):
    return joblib.load(ROOT / row["path"])


def promote(con, version: int, note: str) -> None:
    current = production(con)
    if current is not None:
        con.execute("update model_registry set status = 'archived' where version = ?", [current["version"]])
    con.execute("update model_registry set status = 'production', promoted_at = ? where version = ?",
                [datetime.now(), version])
    _event(con, "promote", version, note)


def reject(con, version: int, note: str) -> None:
    con.execute("update model_registry set status = 'rejected', note = ? where version = ?", [note, version])
    _event(con, "reject", version, note)


def rollback(con, note: str) -> int | None:
    """Текущая версия снимается (rejected), в эксплуатацию возвращается предыдущая."""
    prev = previous_production(con)
    current = production(con)
    if prev is None or current is None:
        return None
    con.execute("update model_registry set status = 'rejected' where version = ?", [current["version"]])
    con.execute("update model_registry set status = 'production', promoted_at = ? where version = ?",
                [datetime.now(), prev["version"]])
    _event(con, "rollback", prev["version"], f"откат с v{current['version']}: {note}")
    return int(prev["version"])


def save_intervals(con, version: int, residuals: pd.DataFrame) -> None:
    """Эмпирический 80%-интервал прогноза по району: квантили ошибок на валидационном окне."""
    q = residuals.groupby("area_num")["resid"].quantile([0.1, 0.9]).unstack().reset_index()
    q.columns = ["area_num", "q10", "q90"]
    q.insert(0, "version", version)
    con.execute("delete from model_intervals where version = ?", [version])
    con.register("q_new", q)
    con.execute("insert into model_intervals select * from q_new")
    con.unregister("q_new")


def history(con) -> pd.DataFrame:
    init(con)
    return con.execute("""
        select version, model, status, train_end, round(valid_wape * 100, 1) as valid_wape_pct,
               strftime(promoted_at, '%Y-%m-%d %H:%M') as promoted, note
        from model_registry order by version
    """).df()
