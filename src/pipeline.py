"""Полный цикл эксплуатации одной командой: python -m src.pipeline (make all; по расписанию — cron/Планировщик).

1. загрузка источников (инкрементально);
2. очистка, проверки качества, витрина;
3. мониторинг production-модели: качество, дрейф, правила переобучения, вывод новой версии, откат;
4. прогноз на следующий день;
5. объяснения для текущей версии модели;
6. снимок базы для дашборда (дашборд читает копию и не мешает записи).
Каждый запуск пишется в pipeline_runs. Исследовательские шаги (сравнение моделей, подбор) — make research.
"""
import json
import logging
import os
import shutil
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config
from src.db import connect
from src.ingest.__main__ import main as ingest_main

log = logging.getLogger("pipeline")


def step_ingest(cfg):
    import sys
    argv, sys.argv = sys.argv, ["ingest", "all"]
    try:
        ingest_main()
    except SystemExit as exc:  # недоступен один из источников — остальные загружены, продолжаем
        if exc.code:
            log.warning("%s", exc.code)
    finally:
        sys.argv = argv


def step_mart(cfg):
    from src.processing.build_mart import create_trips_clean, quality_checks, build_daily_area
    from src.processing.geo import update_point_area
    con = connect(cfg)
    trips_glob = str(Path(cfg["paths"]["data_dir"]) / "raw" / "divvy" / "*.parquet")
    update_point_area(con, cfg, trips_glob)
    create_trips_clean(con, cfg, trips_glob)
    quality_checks(con, trips_glob)
    build_daily_area(con)
    con.close()


def step_monitor(cfg):
    from src.monitor import run
    return run(cfg)["decision"]


def step_forecast(cfg):
    from src.production import ensure_production, forecast_next_day
    con = connect(cfg)
    out = forecast_next_day(con, cfg, ensure_production(con, cfg))
    con.close()
    return f"{out.forecast_date.iloc[0]}: {out.y_pred.sum():.0f} поездок"


def step_explain(cfg):
    from src.explain import global_explanations
    global_explanations(cfg)


def snapshot(cfg) -> None:
    src = Path(cfg["paths"]["db"])
    dst = ROOT / cfg["dashboard"]["snapshot_db"]
    tmp = dst.with_suffix(".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


STEPS = [("загрузка", step_ingest), ("витрина", step_mart), ("мониторинг", step_monitor),
         ("прогноз", step_forecast), ("объяснения", step_explain)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    run_id, started, results = uuid.uuid4().hex[:10], datetime.now(), {}
    for name, step in STEPS:
        log.info("=== %s ===", name)
        try:
            results[name] = {"status": "ok", "info": str(step(cfg) or "")}
        except Exception as exc:  # шаг упал — фиксируем и идём дальше, чтобы дашборд получил то, что есть
            log.error("шаг «%s» завершился ошибкой: %s", name, exc)
            results[name] = {"status": "error", "info": f"{type(exc).__name__}: {exc}"}
            traceback.print_exc()
    con = connect(cfg)
    con.execute("create table if not exists pipeline_runs (run_id varchar, started_at timestamp, "
                "finished_at timestamp, status varchar, steps varchar)")
    status = "ok" if all(r["status"] == "ok" for r in results.values()) else "partial"
    con.execute("insert into pipeline_runs values (?, ?, ?, ?, ?)",
                [run_id, started, datetime.now(), status, json.dumps(results, ensure_ascii=False)])
    con.close()
    snapshot(cfg)
    log.info("Готово (%s): %s", status, pd.Series({k: v["status"] for k, v in results.items()}).to_dict())


if __name__ == "__main__":
    main()
