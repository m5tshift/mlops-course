from __future__ import annotations

import pytest

from src.config import TARGET, feature_columns, load_params
from src.data.generate import generate
from src.data.prepare import clean, split_data
from src.train import build_pipeline


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture(scope="session")
def cols(params):
    return feature_columns(params)


@pytest.fixture(scope="session")
def raw_df():
    return generate(n=2000, seed=7)


@pytest.fixture(scope="session")
def split_dfs(params, raw_df):
    return split_data(clean(raw_df), params)


@pytest.fixture(scope="session")
def trained_pipeline(params, split_dfs, cols):
    """Обучаем один раз на сессию на train-части, чтобы тест качества был честным."""
    train_df, _, _ = split_dfs
    pipe = build_pipeline(params)
    pipe.fit(train_df[cols], train_df[TARGET])
    return pipe
