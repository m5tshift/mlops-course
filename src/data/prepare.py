"""Стадия prepare: сырой CSV -> train/val/test."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Заполняет пропуски в total_charges без удаления строк."""
    cleaned = df.copy()
    if cleaned["total_charges"].isna().any():
        mask = cleaned["total_charges"].isna()
        cleaned.loc[mask, "total_charges"] = (
            cleaned.loc[mask, "monthly_charges"] * cleaned.loc[mask, "tenure_months"]
        )
    return cleaned


def split_data(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Стратифицированное разбиение на train/val/test."""
    d = params["data"]
    seed = params["seed"]

    train_val, test = train_test_split(df, test_size=d["test_size"], random_state=seed, stratify=df[TARGET])
    val_ratio = d["val_size"] / (1.0 - d["test_size"])
    train, val = train_test_split(
        train_val, test_size=val_ratio, random_state=seed, stratify=train_val[TARGET]
    )
    return train, val, test


def main() -> None:
    params = load_params()
    d = params["data"]

    log.info("Загружаю данные из %s", d["raw_path"])
    raw = pd.read_csv(resolve(d["raw_path"]))
    log.info("Загружено %d строк, %d колонок", len(raw), len(raw.columns))

    missing_before = int(raw["total_charges"].isna().sum())
    cleaned = clean(raw)
    if missing_before:
        log.info("Заполнены пропуски в total_charges: %d строк", missing_before)

    train, val, test = split_data(cleaned, params)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        churn_rate = (part[TARGET] == 1).mean()
        log.info("%-5s: %6d строк, %.1f%% оттока", name, len(part), churn_rate * 100)

    processed_dir = Path(resolve(d["processed_dir"]))
    processed_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(processed_dir / "train.csv", index=False)
    val.to_csv(processed_dir / "val.csv", index=False)
    test.to_csv(processed_dir / "test.csv", index=False)

    log.info("Сохранены в %s/", processed_dir)
    log.info("✅ Подготовка завершена")


if __name__ == "__main__":
    main()
