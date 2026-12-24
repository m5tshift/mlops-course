from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]):
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    presets = [DataDriftPreset()]
    if TARGET in reference.columns and TARGET in current.columns:
        presets.append(TargetDriftPreset())

    keep = [c for c in columns + [TARGET] if c in reference.columns and c in current.columns]
    report = Report(metrics=presets)
    report.run(reference_data=reference[keep], current_data=current[keep])
    return report


def summarize(report) -> dict:
    """Извлекает компактную сводку дрейфа для автоматизации."""
    payload = report.as_dict()
    dataset_drift = False
    share = 0.0
    n_drifted = 0
    by_column: dict = {}

    for metric in payload.get("metrics", []):
        res = metric.get("result", {})
        if "dataset_drift" in res:
            dataset_drift = bool(res.get("dataset_drift", False))
            share = float(res.get("share_of_drifted_columns", 0.0))
            n_drifted = int(res.get("number_of_drifted_columns", 0))
        if "drift_by_columns" in res:
            by_column = res.get("drift_by_columns", {})

    drifted_columns = sorted(name for name, info in by_column.items() if info.get("drift_detected"))
    return {
        "dataset_drift": dataset_drift,
        "share_of_drifted_columns": round(share, 4),
        "n_drifted_columns": n_drifted,
        "drifted_columns": drifted_columns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Отчёт Evidently о дрейфе данных")
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--current", default="data/raw/fresh.csv")
    parser.add_argument("--html", default="reports/drift.html")
    parser.add_argument("--json", default="reports/drift.json")
    args = parser.parse_args()

    params = load_params()
    cols = feature_columns(params)
    ref_df = pd.read_csv(resolve(args.reference))
    cur_df = pd.read_csv(resolve(args.current))

    report = build_report(ref_df, cur_df, cols)

    html_path = Path(resolve(args.html))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html_path))

    summary = summarize(report)
    json_path = Path(resolve(args.json))
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    log.info(
        "Отчёт о дрейфе готов: dataset_drift=%s, дрейфующих=%d (%.1f%%): %s",
        summary["dataset_drift"],
        summary["n_drifted_columns"],
        summary["share_of_drifted_columns"] * 100,
        summary["drifted_columns"],
    )


if __name__ == "__main__":
    main()
