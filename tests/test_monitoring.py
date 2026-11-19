"""Мониторинг, реестр версий и единый код признаков для обучения и прогноза (без сети)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from src import registry
from src.config import load_config
from src.features import build_features, feature_columns
from src.monitor import drift_table, evaluate_rules, psi
from tests.test_no_leakage import mart  # noqa: F401  (фикстура с синтетической витриной)


@pytest.fixture
def cfg():
    return load_config()


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi(a, pd.Series(rng.normal(2, 1, 5000))) > 1.0


def test_drift_requires_effect_and_significance(cfg, mart):  # noqa: F811
    feats = build_features(mart, cfg, [1, 2, 3]).dropna(subset=["lag_28"])
    ref, cur = feats[feats.date < "2025-03-15"], feats[feats.date >= "2025-03-15"]
    calm = drift_table(cfg, ref, cur)
    assert calm["drift"].mean() < cfg["monitoring"]["drift_share_threshold"]  # правило дрейфа не срабатывает
    broken = cur.assign(temperature_2m_mean=cur.temperature_2m_mean + 15)
    assert drift_table(cfg, ref, broken).set_index("feature").loc["temperature_2m_mean", "drift"]


def test_rules(cfg):
    calm = pd.DataFrame({"drift": [False] * 10, "psi": [0.05] * 10, "feature": [f"f{i}" for i in range(10)]})
    assert evaluate_rules(cfg, 0.12, 0.12, calm, 10) == []
    assert any("качество" in t for t in evaluate_rules(cfg, 0.2, 0.12, calm, 10))
    wide = calm.assign(drift=[True] * 5 + [False] * 5, psi=[0.4] * 5 + [0.05] * 5)
    assert any("дрейф" in t for t in evaluate_rules(cfg, 0.12, 0.12, wide, 10))
    broken = calm.copy()
    broken.loc[0, ["drift", "psi"]] = [True, 8.0]  # один признак сломан — аномалия входных данных
    assert any("аномалия" in t for t in evaluate_rules(cfg, 0.12, 0.12, broken, 10))
    assert any("возраст" in t for t in evaluate_rules(cfg, 0.12, 0.12, calm, 400))


def test_registry_promote_and_rollback(cfg, tmp_path):
    con = duckdb.connect(":memory:")
    cfg = {**cfg, "paths": {**cfg["paths"], "data_dir": str(tmp_path)}}
    info = {"spec": {"model": "seasonal_naive", "params": {}, "groups": ["lags"]}, "features": ["lag_7"],
            "train_start": "2025-01-01", "train_end": "2025-06-30", "data_hash": "x", "valid_start": "2025-06-01",
            "valid_end": "2025-06-30", "valid_wape": 0.2, "valid_mae": 10.0}
    from src.models import SeasonalNaive
    v1 = registry.register(con, cfg, SeasonalNaive(), info)
    registry.promote(con, v1, "первая")
    v2 = registry.register(con, cfg, SeasonalNaive(), info)
    registry.promote(con, v2, "вторая")
    assert registry.production(con)["version"] == v2
    assert registry.get(con, v1)["status"] == "archived"
    assert registry.rollback(con, "тест") == v1
    assert registry.production(con)["version"] == v1
    assert registry.get(con, v2)["status"] == "rejected"
    events = con.execute("select event from registry_events order by ts").df().event.tolist()
    assert events == ["register", "promote", "register", "promote", "rollback"]


def test_inference_features_equal_training_features(cfg, mart):  # noqa: F811
    """Требование «единый код»: признаки дня D+1, посчитанные при прогнозе (поездок за D+1 ещё нет),
    совпадают с признаками того же дня, посчитанными позже для обучения (когда факт уже известен)."""
    day = mart.date.max()
    history = mart[mart.date < day]
    future_row = mart[mart.date == day].assign(n_trips=np.nan, n_member=np.nan, n_casual=np.nan,
                                               n_electric=np.nan, n_stations=np.nan, median_duration_min=np.nan)
    at_forecast = build_features(pd.concat([history, future_row]), cfg, [1, 2, 3])
    at_training = build_features(mart, cfg, [1, 2, 3])
    cols = [c for c in feature_columns(cfg) if c != "area_num"]
    a = at_forecast[at_forecast.date == day][cols].reset_index(drop=True)
    b = at_training[at_training.date == day][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
