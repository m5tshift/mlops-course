from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import TARGET, feature_columns, load_params, resolve  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402

log = setup_logging()


def eval_roc_auc(model_uri: str, X_test: pd.DataFrame, y_test: pd.Series) -> float:
    model = mlflow.sklearn.load_model(model_uri)
    proba = model.predict_proba(X_test)[:, 1]
    return float(roc_auc_score(y_test, proba))


def pick_candidate_version(client: MlflowClient, name: str, champ_ver: int | None) -> int:
    versions = sorted(
        (int(v.version) for v in client.search_model_versions(f"name='{name}'")),
        reverse=True,
    )
    for ver in versions:
        if ver != champ_ver:
            return ver
    raise RuntimeError(f"Нет версии-кандидата для модели {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение кандидата с champion и промоут")
    parser.add_argument("--version", type=int, default=None, help="Номер версии кандидата")
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.005,
        help="Минимальный прирост ROC-AUC для промоута (по умолчанию 0.005)",
    )
    args = parser.parse_args()

    params = load_params()
    cfg = params["mlflow"]
    name = cfg["registered_model_name"]
    alias = params["service"]["model_alias"]

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()

    try:
        champ_mv = client.get_model_version_by_alias(name, alias)
        champ_ver = int(champ_mv.version)
    except Exception:
        champ_ver = None

    cand_ver = args.version or pick_candidate_version(client, name, champ_ver)
    if cand_ver == champ_ver:
        log.info("Версия v%d уже является @%s", cand_ver, alias)
        return

    test_df = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    cols = feature_columns(params)
    X_test, y_test = test_df[cols], test_df[TARGET]

    cand_auc = eval_roc_auc(f"models:/{name}/{cand_ver}", X_test, y_test)

    if champ_ver is None:
        min_auc = float(params["evaluate"]["min_roc_auc"])
        log.info(
            "Текущего @%s нет. Кандидат v%d: ROC-AUC=%.4f (порог %.4f)", alias, cand_ver, cand_auc, min_auc
        )
        if cand_auc < min_auc:
            log.warning("Промоут отклонён: ROC-AUC ниже min_roc_auc")
            return
    else:
        champ_auc = eval_roc_auc(f"models:/{name}@{alias}", X_test, y_test)
        delta = cand_auc - champ_auc
        log.info(
            "Сравнение на тесте: @%s v%d=%.4f vs кандидат v%d=%.4f (delta=%+.4f, порог %+.4f)",
            alias,
            champ_ver,
            champ_auc,
            cand_ver,
            cand_auc,
            delta,
            args.min_delta,
        )
        if delta < args.min_delta:
            log.warning("Промоут отклонён: прирост %.4f меньше порога %.4f", delta, args.min_delta)
            return

    client.set_registered_model_alias(name, alias, str(cand_ver))
    client.transition_model_version_stage(
        name=name,
        version=str(cand_ver),
        stage="Production",
        archive_existing_versions=True,
    )
    log.info("✅ Версия v%d переведена в @%s и Production", cand_ver, alias)


if __name__ == "__main__":
    main()
