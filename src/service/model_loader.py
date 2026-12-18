from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import joblib

from src.config import feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


class SignatureMismatchError(RuntimeError):
    """Сигнатура модели в реестре не совпадает с признаками в params.yaml."""


class ModelHolder:
    def __init__(self) -> None:
        self.model = None
        self.version = "not-loaded"
        self._details: dict | None = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        params = load_params()
        if params.get("mlflow", {}).get("enabled") and self._try_registry(params):
            return
        self._load_local(params)

    def check_signature(self, model_uri: str, params: dict | None = None) -> None:
        import mlflow

        signature = mlflow.models.get_model_info(model_uri).signature
        if signature is None:
            log.warning("У модели нет сигнатуры — обучите с input_example")
            return

        expected = set(feature_columns(params or load_params()))
        actual = {col.name for col in signature.inputs.inputs}
        if actual != expected:
            extra = sorted(actual - expected)
            missing = sorted(expected - actual)
            raise SignatureMismatchError(
                f"Сигнатура разошлась с params.yaml: лишние {extra}, недостающие {missing}"
            )

    def _fetch_registry_details(self, params: dict) -> dict:
        import mlflow
        from mlflow.tracking import MlflowClient

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"]
        mlflow.set_tracking_uri(tracking_uri)
        name = params["mlflow"]["registered_model_name"]
        alias = params["service"]["model_alias"]

        client = MlflowClient()
        mv = client.get_model_version_by_alias(name, alias)
        run = client.get_run(mv.run_id)
        registered_at = datetime.fromtimestamp(mv.creation_timestamp / 1000, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

        return {
            "source": "registry",
            "name": name,
            "alias": alias,
            "version": int(mv.version),
            "registered_at": registered_at,
            "git_sha": run.data.tags.get("git_sha", "unknown"),
            "run_id": mv.run_id,
        }

    def _try_registry(self, params: dict) -> bool:
        try:
            import mlflow
            import mlflow.sklearn

            tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"]
            mlflow.set_tracking_uri(tracking_uri)
            name = params["mlflow"]["registered_model_name"]
            alias = params["service"]["model_alias"]
            model_uri = f"models:/{name}@{alias}"

            details = self._fetch_registry_details(params)
            self.check_signature(model_uri, params)
            self.model = mlflow.sklearn.load_model(model_uri)
            self._details = details
            self.version = f"registry:{name}@{alias}:v{details['version']}"
            return True
        except SignatureMismatchError:
            raise
        except Exception as exc:
            log.warning("MLflow Registry недоступен (%s), берём локальный файл", exc)
            return False

    def _load_local(self, params: dict) -> None:
        model_path = resolve(params["service"]["model_path"])
        self.model = joblib.load(model_path)

        meta_path = resolve("models/model_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        model_name = meta.get("model", "unknown")
        sha = meta.get("git_sha", "unknown")

        self.version = f"local:{model_name}@{sha}"
        self._details = {
            "source": "local",
            "name": model_name,
            "alias": None,
            "version": None,
            "registered_at": None,
            "git_sha": sha,
            "run_id": None,
        }

    def get_version_details(self) -> dict:
        """Возвращает номер версии, дату регистрации и git_sha модели."""
        if self._details is not None:
            return dict(self._details)
        params = load_params()
        if params.get("mlflow", {}).get("enabled"):
            try:
                return self._fetch_registry_details(params)
            except Exception as exc:
                log.warning("Не удалось получить детали из реестра (%s)", exc)
        meta_path = resolve("models/model_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return {
            "source": "local",
            "name": meta.get("model", "unknown"),
            "alias": None,
            "version": None,
            "registered_at": None,
            "git_sha": meta.get("git_sha", "unknown"),
            "run_id": None,
        }


holder = ModelHolder()
