from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import TARGET
from src.data.prepare import clean
from src.train import build_pipeline


def test_more_support_calls_increase_churn_risk(trained_pipeline, raw_df, cols):
    """Направленный тест: больше обращений в поддержку -> выше риск оттока."""
    base = clean(raw_df)[cols].head(200).copy()
    calm, angry = base.copy(), base.copy()
    calm.loc[:, "num_support_calls"] = 0
    angry.loc[:, "num_support_calls"] = 8

    assert (
        trained_pipeline.predict_proba(angry)[:, 1].mean() > trained_pipeline.predict_proba(calm)[:, 1].mean()
    )


def test_longer_contract_reduces_churn_risk(trained_pipeline, raw_df, cols):
    """Направленный тест: двухлетний контракт снижает риск оттока по сравнению с помесячным."""
    base = clean(raw_df)[cols].head(200).copy()
    monthly, two_year = base.copy(), base.copy()
    monthly.loc[:, "contract_type"] = "month-to-month"
    two_year.loc[:, "contract_type"] = "two_year"

    assert (
        trained_pipeline.predict_proba(two_year)[:, 1].mean()
        < trained_pipeline.predict_proba(monthly)[:, 1].mean()
    )


def test_tech_support_reduces_churn_risk(trained_pipeline, raw_df, cols):
    """Собственный поведенческий тест: наличие техподдержки снижает риск оттока.

    Ловит инверсию бинарного признака has_tech_support, потерю бинарных колонок
    в ColumnTransformer или сдвиг/порчу целевой переменной при обучении.
    """
    base = clean(raw_df)[cols].head(200).copy()
    without_support, with_support = base.copy(), base.copy()
    without_support.loc[:, "has_tech_support"] = 0
    with_support.loc[:, "has_tech_support"] = 1

    assert (
        trained_pipeline.predict_proba(with_support)[:, 1].mean()
        < trained_pipeline.predict_proba(without_support)[:, 1].mean()
    )


def test_probabilities_are_valid(trained_pipeline, split_dfs, cols):
    """Вероятности лежат в [0, 1] и не вырождены в константу."""
    _, _, test_df = split_dfs
    proba = trained_pipeline.predict_proba(test_df[cols])[:, 1]
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert proba.std() > 0.01, "модель выдаёт почти константу — признак сломанного обучения"


def test_prediction_is_row_independent(trained_pipeline, split_dfs, cols):
    """Предсказание для клиента не зависит от остальных строк в батче."""
    _, _, test_df = split_dfs
    X = test_df[cols]
    p_single = trained_pipeline.predict_proba(X.head(1))[:, 1][0]
    p_batch = trained_pipeline.predict_proba(X.head(50))[:, 1][0]
    assert abs(p_single - p_batch) < 1e-9


def test_model_passes_quality_threshold(trained_pipeline, split_dfs, cols):
    """Модель превосходит базовый порог ROC-AUC > 0.70 на отложенной выборке."""
    _, _, test_df = split_dfs
    proba = trained_pipeline.predict_proba(test_df[cols])[:, 1]
    score = roc_auc_score(test_df[TARGET], proba)
    assert score > 0.70, f"ROC-AUC на тесте слишком низкий: {score:.4f}"


def test_retraining_is_deterministic(params, split_dfs, cols):
    """Повторное обучение на тех же данных даёт идентичные вероятности."""
    train_df, _, test_df = split_dfs
    pipe_a = build_pipeline(params).fit(train_df[cols], train_df[TARGET])
    pipe_b = build_pipeline(params).fit(train_df[cols], train_df[TARGET])
    np.testing.assert_allclose(
        pipe_a.predict_proba(test_df[cols]),
        pipe_b.predict_proba(test_df[cols]),
    )


def test_duplicate_row_does_not_change_prediction(trained_pipeline, raw_df, cols):
    """Метаморфный тест 1: дублирование клиента даёт одинаковые вероятности."""
    row = clean(raw_df)[cols].head(1)
    doubled = pd.concat([row, row], ignore_index=True)
    proba = trained_pipeline.predict_proba(doubled)[:, 1]
    assert abs(proba[0] - proba[1]) < 1e-12


def test_extra_unused_column_does_not_change_prediction(trained_pipeline, raw_df, cols):
    """Метаморфный тест 2: лишняя колонка вне feature_columns не меняет ответ модели."""
    sample = clean(raw_df)[cols].head(20).copy()
    with_extra = sample.copy()
    with_extra["unused_marketing_flag"] = 999
    np.testing.assert_allclose(
        trained_pipeline.predict_proba(sample),
        trained_pipeline.predict_proba(with_extra),
    )


@pytest.mark.slow
def test_batch_inference_is_fast_enough(trained_pipeline, raw_df, cols):
    """Тест производительности: 1000 строк предсказываются быстрее 1 секунды."""
    batch = clean(raw_df)[cols].sample(1000, replace=True, random_state=0)
    start = time.perf_counter()
    trained_pipeline.predict_proba(batch)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"инференс 1000 строк занял {elapsed:.2f} с"
