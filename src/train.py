"""Стадия train.

TODO (занятие 1): перенести сюда логику из notebooks/baseline_notebook.py,
исправив всё, что вы в ней нашли.

Обязательно:
  * никаких абсолютных путей — только src.config.resolve();
  * никаких магических чисел — только params.yaml;
  * зафиксированный seed;
  * модель сохраняется в models/model.joblib вместе с препроцессором;
  * метрики пишутся в reports/train_metrics.json.

Запуск: python -m src.train
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess

import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import load_params, resolve
from src.features import build_preprocessor
from src.logging_setup import setup_logging

log = setup_logging()


def build_model(params: dict):
    name = params["train"]["model"]
    seed = params["seed"]
    cfg = params["train"].get(name, {})

    if name == "logreg":
        return LogisticRegression(random_state=seed, **cfg)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **cfg)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **cfg)


def build_pipeline(params: dict) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(params)),
            ("model", build_model(params)),
        ]
    )


def git_sha() -> str:
    """Короткий хеш текущего коммита. В копии без .git обучение падать не должно."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def data_md5(path: str = "data/raw/churn.csv") -> str:
    try:
        with open(resolve("dvc.lock"), encoding="utf-8") as f:
            lock = yaml.safe_load(f)
        for out in lock["stages"]["generate"]["outs"]:
            if out["path"] == path:
                return out["md5"]
    except Exception:
        pass
    return "unknown"


def log_to_mlflow(params, pipe, metrics, input_example, y_val, y_pred_proba, y_pred) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

    cfg = params["mlflow"]
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or cfg["tracking_uri"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["experiment_name"])

    name = params["train"]["model"]
    with mlflow.start_run():
        mlflow.log_params(
            {
                "model": name,
                "seed": params["seed"],
                "threshold": params["evaluate"]["threshold"],
            }
        )
        mlflow.log_params({f"{name}.{k}": v for k, v in params["train"][name].items()})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("git_sha", git_sha())
        mlflow.set_tag("data_md5", data_md5())
        mlflow.log_artifact(str(resolve("params.yaml")))

        roc_path = resolve("reports/roc_curve.png")
        fig, ax = plt.subplots(figsize=(5, 5))
        RocCurveDisplay.from_predictions(y_val, y_pred_proba, ax=ax)
        fig.savefig(roc_path, dpi=100, bbox_inches="tight")
        mlflow.log_artifact(str(roc_path))
        plt.close(fig)

        cm_path = resolve("reports/confusion_matrix.png")
        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_predictions(y_val, y_pred, ax=ax)
        fig.savefig(cm_path, dpi=100, bbox_inches="tight")
        mlflow.log_artifact(str(cm_path))
        plt.close(fig)

        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=cfg["registered_model_name"],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    params = load_params()

    # Импорты
    import json
    from pathlib import Path

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import auc, f1_score, precision_recall_curve, roc_auc_score

    from src.config import TARGET, feature_columns, resolve

    # Страховка: глобальный генератор NumPy, если какая-то библиотека возьмёт его без random_state
    np.random.seed(params["seed"])

    # 1. Загружаем данные
    log.info("Загружаю данные...")
    d = params["data"]
    processed_dir = resolve(d["processed_dir"])

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    log.info(f"train: {len(train_df)} строк, {(train_df[TARGET] == 1).mean():.1%} оттока")
    log.info(f"val  : {len(val_df)} строк, {(val_df[TARGET] == 1).mean():.1%} оттока")

    # 2. Признаки и целевая переменная
    cols = feature_columns(params)
    X_train = train_df[cols]
    y_train = train_df[TARGET]
    X_val = val_df[cols]
    y_val = val_df[TARGET]

    # 3. Строим Pipeline (препроцессор + модель)
    log.info("Построение Pipeline...")
    pipe = build_pipeline(params)

    # 4. Обучаем
    log.info("Обучение...")
    pipe.fit(X_train, y_train)

    # 5. Предсказываем на валидации
    # Порог из конфига, а не неявные 0.5 из predict(): тот же, что в evaluate.py
    y_pred_proba = pipe.predict_proba(X_val)[:, 1]
    y_pred = (y_pred_proba >= params["evaluate"]["threshold"]).astype(int)

    # 6. Считаем метрики
    roc_auc = roc_auc_score(y_val, y_pred_proba)
    f1 = f1_score(y_val, y_pred)

    # Считаем PR-AUC
    precision, recall, _ = precision_recall_curve(y_val, y_pred_proba)
    pr_auc = auc(recall, precision)

    log.info(f"✅ ROC-AUC: {roc_auc:.4f}")
    log.info(f"✅ PR-AUC:  {pr_auc:.4f}")
    log.info(f"✅ F1:      {f1:.4f}")

    # 7. Сохраняем модель
    models_dir = Path(resolve("models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "model.joblib"
    joblib.dump(pipe, model_path)
    log.info(f"Модель сохранена в {model_path}")

    # 8. Сохраняем метрики в JSON
    metrics = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "f1": float(f1),
    }

    reports_dir = Path(resolve("reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "train_metrics.json"

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")  # иначе end-of-file-fixer правит файл после каждого обучения

    log.info(f"Метрики сохранены в {metrics_path}")

    # 9. Паспорт модели
    meta = {
        "model": params["train"]["model"],
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "features": cols,
        "metrics": metrics,
    }
    meta_path = models_dir / "model_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")

    log.info(f"Паспорт модели сохранён в {meta_path}")

    if params.get("mlflow", {}).get("enabled") and not args.no_mlflow:
        log_to_mlflow(params, pipe, metrics, train_df[cols].head(5), y_val, y_pred_proba, y_pred)
        log.info("Прогон залогирован в MLflow")


if __name__ == "__main__":
    main()
