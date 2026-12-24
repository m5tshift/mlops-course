"""Стадия evaluate: оценка модели на отложенном тесте и порог качества.

Тест трогается только здесь, один раз, скриптом. Валидацию смотрят при подборе
параметров и незаметно подгоняют модель под неё, поэтому оценка на тесте —
отдельная стадия, а не строчка в конце train.py.

Код возврата 1, если ROC-AUC ниже evaluate.min_roc_auc: на занятии 9 эту
команду запускает CI, и падение по метрике не пускает изменение в main.

Запуск: python -m src.evaluate
"""

from __future__ import annotations

import json
import sys

import joblib
import pandas as pd
from sklearn.metrics import auc, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def main() -> None:
    params = load_params()
    e = params["evaluate"]

    # 1. Модель и тестовая выборка
    model_path = resolve("models/model.joblib")
    log.info(f"Загружаю модель из {model_path}")
    pipe = joblib.load(model_path)

    test_df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    log.info(f"test : {len(test_df)} строк, {(test_df[TARGET] == 1).mean():.1%} оттока")

    X_test = test_df[feature_columns(params)]
    y_test = test_df[TARGET]

    # 2. Метрики: порог для F1 берётся из конфига, а не неявные 0.5 из predict()
    proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (proba >= e["threshold"]).astype(int)

    precision, recall, _ = precision_recall_curve(y_test, proba)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(auc(recall, precision)),
        "f1": float(f1_score(y_test, y_pred)),
        "threshold": float(e["threshold"]),
    }

    log.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    log.info(f"PR-AUC:  {metrics['pr_auc']:.4f}")
    log.info(f"F1:      {metrics['f1']:.4f} (порог {metrics['threshold']})")

    # 3. Метрики пишем до проверки порога: при падении отчёт тоже нужен
    metrics_path = resolve("reports/eval_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    log.info(f"Метрики сохранены в {metrics_path}")

    # 3б. Точки ROC-кривой для dvc plots
    fpr, tpr, _ = roc_curve(y_test, proba)
    step = max(1, len(fpr) // 200)
    points = [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step])]

    roc_path = resolve("reports/roc.json")
    with open(roc_path, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=2)
        f.write("\n")
    log.info(f"ROC-кривая сохранена в {roc_path}")

    # 3в. Качество по сегментам и отчёт reports/SEGMENTS.md
    seg_df = test_df.copy()
    seg_df["_proba"] = proba
    seg_df["tenure_bin"] = pd.cut(
        seg_df["tenure_months"],
        bins=[0, 12, 36, 1000],
        labels=["0-12 мес", "13-36 мес", "37+ мес"],
    )

    seg_rows: list[tuple[str, str, int, float, float]] = []
    failed_segments: list[str] = []
    seg_gate = float(e.get("min_roc_auc_segment", 0.70))

    for col in ["contract_type", "internet_service", "tenure_bin"]:
        for seg_name, group in seg_df.groupby(col, observed=False):
            if group[TARGET].nunique() < 2:
                continue
            seg_auc = float(roc_auc_score(group[TARGET], group["_proba"]))
            diff = seg_auc - metrics["roc_auc"]
            seg_rows.append((col, str(seg_name), len(group), seg_auc, diff))
            if len(group) > 200 and seg_auc < seg_gate:
                failed_segments.append(f"{col}={seg_name} (n={len(group)}, ROC-AUC={seg_auc:.4f})")

    seg_lines = [
        "# Качество модели по сегментам (test)",
        "",
        f"Общий ROC-AUC на тесте: **{metrics['roc_auc']:.4f}** (порог по сегментам `> 200` строк: `{seg_gate:.2f}`).",
        "",
        "| Разбиение | Сегмент | Размер | ROC-AUC | Δ от общего |",
        "|---|---|---:|---:|---:|",
    ]
    for col, seg_name, size, seg_auc, diff in seg_rows:
        seg_lines.append(f"| `{col}` | `{seg_name}` | {size} | {seg_auc:.4f} | {diff:+.4f} |")

    seg_path = resolve("reports/SEGMENTS.md")
    seg_path.write_text("\n".join(seg_lines) + "\n", encoding="utf-8")
    log.info(f"Отчёт по сегментам сохранён в {seg_path}")

    # 4. Порог качества (общий и по сегментам)
    gate = e["min_roc_auc"]
    if metrics["roc_auc"] < gate:
        log.error("ROC-AUC %.4f ниже порога %.4f", metrics["roc_auc"], gate)
        sys.exit(1)

    if failed_segments:
        log.error("Сегменты ниже порога %.4f: %s", seg_gate, "; ".join(failed_segments))
        sys.exit(1)

    log.info(f"✅ ROC-AUC {metrics['roc_auc']:.4f} не ниже порога {gate} (все сегменты > 200 ≥ {seg_gate})")


if __name__ == "__main__":
    main()
