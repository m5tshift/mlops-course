from __future__ import annotations

import pandas as pd

from src.config import TARGET, feature_columns
from src.data.generate import generate
from src.data.prepare import clean, split_data


def test_schema_is_complete(raw_df, params):
    """Все колонки из params.yaml и целевая переменная присутствуют в данных."""
    missing = set(feature_columns(params) + [TARGET]) - set(raw_df.columns)
    assert not missing, f"в датасете нет колонок: {missing}"


def test_target_is_not_degenerate(raw_df):
    """Защита от вырожденного таргета (все нули или все единицы)."""
    rate = raw_df[TARGET].mean()
    assert 0.05 < rate < 0.60, f"подозрительный churn rate: {rate:.3f}"


def test_generation_is_reproducible():
    a = generate(n=500, seed=123)
    b = generate(n=500, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_value_ranges(raw_df):
    """Числовые признаки лежат в физически допустимых границах."""
    assert raw_df["tenure_months"].between(1, 72).all()
    assert raw_df["monthly_charges"].between(15.0, 180.0).all()
    assert (raw_df["num_support_calls"] >= 0).all()


def test_clean_removes_missing_values(raw_df):
    """clean() заполняет пропуски в total_charges без потери строк."""
    assert raw_df["total_charges"].isna().any()
    cleaned = clean(raw_df)
    assert len(cleaned) == len(raw_df)
    assert cleaned.isna().sum().sum() == 0


def test_split_is_deterministic_and_disjoint(raw_df, params):
    """Повторный сплит даёт те же выборки, а клиенты не пересекаются между частями."""
    cleaned = clean(raw_df)
    tr1, va1, te1 = split_data(cleaned, params)
    tr2, va2, te2 = split_data(cleaned, params)

    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)
    pd.testing.assert_frame_equal(te1, te2)

    ids_tr = set(tr1["customer_id"])
    ids_va = set(va1["customer_id"])
    ids_te = set(te1["customer_id"])
    assert ids_tr.isdisjoint(ids_va)
    assert ids_tr.isdisjoint(ids_te)
    assert ids_va.isdisjoint(ids_te)


def test_no_duplicate_customers(raw_df):
    """В датасете нет дубликатов customer_id."""
    assert raw_df["customer_id"].is_unique


def test_no_target_or_id_leakage_in_features(params):
    """Целевая переменная и идентификатор клиента не входят в список признаков."""
    cols = set(feature_columns(params))
    assert TARGET not in cols
    assert "customer_id" not in cols
