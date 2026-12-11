from __future__ import annotations

import numpy as np

from src.data.prepare import clean
from src.features import build_preprocessor


def test_unknown_category_does_not_crash(params, raw_df, cols):
    """Незнакомая категория на инференсе не должна ронять препроцессор."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    unseen = df.head(1).copy()
    unseen.loc[:, "contract_type"] = "lifetime"
    transformed = pre.transform(unseen)
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()


def test_column_order_does_not_matter(params, raw_df, cols):
    """ColumnTransformer выбирает признаки по имени, порядок колонок не влияет на результат."""
    df = clean(raw_df)[cols]
    pre = build_preprocessor(params).fit(df)
    sample = df.head(10)
    shuffled = sample[list(reversed(cols))]
    np.testing.assert_allclose(pre.transform(sample), pre.transform(shuffled))


def test_single_row_dataframe_works(trained_pipeline, raw_df, cols):
    """Препроцессор и пайплайн корректно обрабатывают датафрейм из одной строки."""
    one_row = clean(raw_df)[cols].head(1)
    proba = trained_pipeline.predict_proba(one_row)[:, 1]
    assert proba.shape == (1,)
    assert np.isfinite(proba[0])
    assert 0.0 <= proba[0] <= 1.0
