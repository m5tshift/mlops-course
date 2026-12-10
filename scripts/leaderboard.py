from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from src.config import load_params, resolve  # noqa: E402


def get_champion_run_id(model_name: str) -> str | None:
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(model_name, "champion")
        return mv.run_id
    except Exception:
        return None


def fmt(value: object, digits: int | None = None) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    if digits is not None:
        return f"{float(value):.{digits}f}"
    text = str(value).strip()
    return text if text else "—"


def format_model_params(row) -> str:
    model = fmt(row.get("params.model"))
    if model == "—":
        return "—"
    prefix = f"params.{model}."
    items = []
    for col in sorted(row.index):
        if col.startswith(prefix):
            val = fmt(row.get(col))
            if val != "—":
                items.append(f"{col.removeprefix(prefix)}={val}")
    return ", ".join(items) if items else "—"


def main() -> None:
    params = load_params()
    cfg = params["mlflow"]

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    runs = mlflow.search_runs(
        experiment_names=[cfg["experiment_name"]],
        order_by=["metrics.roc_auc DESC"],
        max_results=5,
    )

    champion_run_id = get_champion_run_id(cfg["registered_model_name"])

    lines = [
        "# Таблица лидеров MLflow (топ-5 по ROC-AUC)",
        "",
        "| Чемпион | Модель | Параметры | ROC-AUC | PR-AUC | F1 | git_sha | Дата |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]

    for _, row in runs.iterrows():
        run_id = row.get("run_id")
        is_champ = "🏆" if champion_run_id and run_id == champion_run_id else ""
        model = fmt(row.get("params.model"))
        mparams = format_model_params(row)
        roc_auc = fmt(row.get("metrics.roc_auc"), 4)
        pr_auc = fmt(row.get("metrics.pr_auc"), 4)
        f1 = fmt(row.get("metrics.f1"), 4)
        sha = fmt(row.get("tags.git_sha"))
        start = row.get("start_time")
        date_str = start.strftime("%Y-%m-%d %H:%M") if hasattr(start, "strftime") else fmt(start)
        lines.append(
            f"| {is_champ} | `{model}` | `{mparams}` | {roc_auc} | {pr_auc} | {f1} | `{sha}` | {date_str} |"
        )

    if champion_run_id is None:
        lines.append("")
        lines.append("Чемпион в реестре MLflow пока не назначен.")

    out_path = resolve("reports/LEADERBOARD.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Сохранено в {out_path} ({len(runs)} прогонов)")


if __name__ == "__main__":
    main()
