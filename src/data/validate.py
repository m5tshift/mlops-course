"""Стадия validate: проверка подготовленных данных перед обучением."""

from __future__ import annotations

import json
import sys

import pandas as pd

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()

CHECKS = {
    "min_rows": lambda df, p: len(df) >= p["min_rows"],
    "max_missing_share": lambda df, p: df.isna().mean().max() <= p["max_missing_share"],
    "target_rate": lambda df, p: p["target_rate"][0] < df[TARGET].mean() < p["target_rate"][1],
    "no_duplicate_customers": lambda df, p: not df["customer_id"].duplicated().any(),
    "tenure_range": lambda df, p: df["tenure_months"].between(0, 200).all(),
}


def main() -> None:
    params = load_params()
    v = params["validate"]

    train_path = resolve(params["data"]["processed_dir"]) / "train.csv"
    df = pd.read_csv(train_path)
    log.info("Проверяю %s (%d строк)", train_path, len(df))

    passed: list[str] = []
    failed: list[str] = []

    for name, fn in CHECKS.items():
        if bool(fn(df, v)):
            passed.append(name)
            log.info("✅ %s", name)
        else:
            failed.append(name)
            log.error("❌ %s", name)

    report = {
        "ok": len(failed) == 0,
        "rows": len(df),
        "passed": passed,
        "failed": failed,
    }
    report_path = resolve("reports/validation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    log.info("Отчёт валидации сохранён в %s", report_path)

    if failed:
        log.error("Валидация не пройдена: %d ошибок", len(failed))
        sys.exit(1)

    log.info("✅ Все проверки пройдены (%d/%d)", len(passed), len(CHECKS))


if __name__ == "__main__":
    main()
