import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session
from xgboost import XGBClassifier, XGBRegressor

from app.core.config import get_settings
from app.core.exceptions import AutoGuardError
from app.core.logging import get_logger
from app.db.models import ModelVersion, PredictionRecord, RegisteredModel

logger = get_logger(__name__)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build_estimator(algorithm: str, task_type: str, seed: int = 42, class_weight: Optional[str] = "balanced") -> Pipeline:
    if task_type == "classification":
        if algorithm == "random_forest":
            clf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=seed, class_weight=class_weight)
        elif algorithm == "xgboost":
            clf = XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=seed, eval_metric="logloss")
        elif algorithm == "logistic_regression":
            clf = LogisticRegression(max_iter=1000, random_state=seed, class_weight=class_weight)
        elif algorithm == "gradient_boosting":
            clf = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=seed)
        else:
            raise AutoGuardError(status_code=400, code="INVALID_ALGORITHM", message=f"Unsupported algorithm: {algorithm}")
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", clf)])
    else:
        if algorithm == "random_forest":
            reg = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=seed)
        elif algorithm == "xgboost":
            reg = XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=seed)
        elif algorithm == "gradient_boosting":
            reg = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=seed)
        else:
            reg = RandomForestRegressor(n_estimators=100, random_state=seed)
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", reg)])


def compute_baseline_stats(df: pd.DataFrame, feature_names: List[str]) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    for col in feature_names:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) == 0:
            stats[col] = {"mean": 0.0, "std": 1.0, "min": 0.0, "max": 0.0, "q25": 0.0, "q50": 0.0, "q75": 0.0, "hist_counts": [], "hist_edges": []}
            continue
        counts, edges = np.histogram(series.to_numpy(), bins=10)
        stats[col] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 1.0,
            "min": float(series.min()),
            "max": float(series.max()),
            "q25": float(series.quantile(0.25)),
            "q50": float(series.quantile(0.50)),
            "q75": float(series.quantile(0.75)),
            "hist_counts": [int(c) for c in counts],
            "hist_edges": [float(e) for e in edges],
        }
    return stats


def evaluate_pipeline(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, task_type: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    preds = pipeline.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_sample_ms = elapsed_ms / max(len(X_test), 1)

    if task_type == "classification":
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        roc = None
        if hasattr(pipeline, "predict_proba") and len(np.unique(y_test)) == 2:
            probs = pipeline.predict_proba(X_test)[:, 1]
            roc = float(roc_auc_score(y_test, probs))
        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc, 4) if roc is not None else None,
            "latency_ms_per_sample": round(per_sample_ms, 4),
            "test_samples": int(len(X_test)),
        }
    else:
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        return {
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "latency_ms_per_sample": round(per_sample_ms, 4),
            "test_samples": int(len(X_test)),
        }


def log_to_mlflow(model_name: str, version: str, algorithm: str, metrics: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
    settings = get_settings()
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(f"autoguard-{model_name}")
        with mlflow.start_run(run_name=f"{model_name}-{version}") as run:
            mlflow.log_params({"algorithm": algorithm, "version": version, **params})
            numeric_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None}
            mlflow.log_metrics(numeric_metrics)
            return run.info.run_id
    except Exception as exc:
        logger.warning(f"MLflow logging skipped: {exc}")
        return None


class ModelRegistryService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()

    def _artifacts_root(self) -> Path:
        root = Path(self.settings.ARTIFACTS_DIR).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def register_and_train(
        self,
        *,
        name: str,
        description: str,
        task_type: str,
        algorithm: str,
        feature_names: List[str],
        target_name: str,
        operating_mode: str,
        training_data: List[Dict[str, Any]],
        seed: int = 42,
    ) -> RegisteredModel:
        existing = self.db.query(RegisteredModel).filter(RegisteredModel.name == name).first()
        if existing:
            raise AutoGuardError(status_code=409, code="MODEL_EXISTS", message=f"Model '{name}' already exists")

        df = pd.DataFrame(training_data)
        missing_cols = [c for c in feature_names + [target_name] if c not in df.columns]
        if missing_cols:
            raise AutoGuardError(status_code=400, code="SCHEMA_MISMATCH", message=f"Missing columns in training data: {missing_cols}")

        X = df[feature_names].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(df[target_name], errors="coerce")
        valid_mask = y.notna()
        X, y = X.loc[valid_mask], y.loc[valid_mask]
        if len(X) < 20:
            raise AutoGuardError(status_code=400, code="INSUFFICIENT_DATA", message="At least 20 valid training rows required")

        stratify = y if (task_type == "classification" and y.nunique() >= 2 and y.value_counts().min() >= 2) else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=stratify)

        pipeline = build_estimator(algorithm, task_type, seed=seed)
        pipeline.fit(X_train, y_train)
        metrics = evaluate_pipeline(pipeline, X_test, y_test, task_type)
        baseline_stats = compute_baseline_stats(X_train, feature_names)

        # Store bounded reference sample (up to 300 rows) for drift detection & digital twin
        ref_sample = df[feature_names + [target_name]].head(300).to_dict(orient="records")

        model_obj = RegisteredModel(
            name=name,
            description=description,
            task_type=task_type,
            feature_names=feature_names,
            feature_schema={f: "float" for f in feature_names},
            target_name=target_name,
            operating_mode=operating_mode,
            baseline_stats=baseline_stats,
            reference_data=ref_sample,
        )
        self.db.add(model_obj)
        self.db.flush()

        version_str = "v1.0.0"
        model_dir = self._artifacts_root() / model_obj.id
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / f"{version_str}.joblib"
        joblib.dump(pipeline, artifact_path)
        sha256 = compute_sha256(artifact_path)

        mlflow_run_id = log_to_mlflow(name, version_str, algorithm, metrics, {"seed": seed, "train_rows": len(X_train)})

        version_obj = ModelVersion(
            model_id=model_obj.id,
            version=version_str,
            algorithm=algorithm,
            artifact_path=str(artifact_path),
            artifact_sha256=sha256,
            mlflow_run_id=mlflow_run_id,
            status="champion",
            metrics=metrics,
            training_metadata={"seed": seed, "train_rows": len(X_train), "test_rows": len(X_test)},
        )
        self.db.add(version_obj)
        self.db.flush()

        model_obj.champion_version_id = version_obj.id
        self.db.commit()
        self.db.refresh(model_obj)
        return model_obj

    def load_version_artifact(self, version: ModelVersion) -> Pipeline:
        path = Path(version.artifact_path).resolve()
        artifacts_root = self._artifacts_root()
        if not str(path).startswith(str(artifacts_root)):
            raise AutoGuardError(status_code=403, code="UNSAFE_ARTIFACT_PATH", message="Artifact path outside trusted directory")
        if not path.exists():
            raise AutoGuardError(status_code=404, code="ARTIFACT_NOT_FOUND", message="Model artifact file missing")
        actual_hash = compute_sha256(path)
        if actual_hash != version.artifact_sha256:
            raise AutoGuardError(status_code=500, code="ARTIFACT_TAMPERED", message="Artifact SHA-256 verification failed")
        return joblib.load(path)

    def predict(
        self,
        model_id: str,
        records: List[Dict[str, Any]],
        ground_truth: Optional[List[float]] = None,
        version_id: Optional[str] = None,
    ) -> Tuple[ModelVersion, float, List[Dict[str, Any]]]:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        target_vid = version_id or model.champion_version_id
        version = self.db.query(ModelVersion).filter(ModelVersion.id == target_vid, ModelVersion.model_id == model_id).first()
        if not version:
            raise AutoGuardError(status_code=404, code="VERSION_NOT_FOUND", message="Model version not found")

        pipeline = self.load_version_artifact(version)
        feature_names = model.feature_names

        t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        valid_rows: List[List[float]] = []
        valid_indices: List[int] = []

        for idx, rec in enumerate(records):
            missing_keys = [f for f in feature_names if f not in rec]
            if missing_keys:
                results.append({"prediction": None, "probabilities": None, "confidence": None, "schema_valid": False, "has_missing": True, "error": f"Missing keys: {missing_keys}"})
                continue

            row_vals: List[float] = []
            has_nan = False
            bad_type = False
            for f in feature_names:
                val = rec.get(f)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    has_nan = True
                    row_vals.append(np.nan)
                else:
                    try:
                        row_vals.append(float(val))
                    except (TypeError, ValueError):
                        bad_type = True
                        break
            if bad_type:
                results.append({"prediction": None, "probabilities": None, "confidence": None, "schema_valid": False, "has_missing": has_nan, "error": "Non-numeric feature value"})
                continue

            valid_indices.append(idx)
            valid_rows.append(row_vals)
            results.append({"prediction": None, "probabilities": None, "confidence": None, "schema_valid": True, "has_missing": has_nan, "error": None})

        if valid_rows:
            X_batch = pd.DataFrame(valid_rows, columns=feature_names)
            preds = pipeline.predict(X_batch)
            probs = pipeline.predict_proba(X_batch) if hasattr(pipeline, "predict_proba") else None
            for i, orig_idx in enumerate(valid_indices):
                results[orig_idx]["prediction"] = float(preds[i])
                if probs is not None:
                    p_list = [round(float(p), 4) for p in probs[i]]
                    results[orig_idx]["probabilities"] = p_list
                    results[orig_idx]["confidence"] = round(float(max(p_list)), 4)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        per_rec_ms = round(total_ms / max(len(records), 1), 3)

        for idx, rec in enumerate(records):
            item = results[idx]
            gt = ground_truth[idx] if (ground_truth and idx < len(ground_truth)) else None
            self.db.add(
                PredictionRecord(
                    model_id=model.id,
                    version_id=version.id,
                    features_json=rec,
                    prediction=item["prediction"],
                    probabilities=item["probabilities"],
                    confidence=item["confidence"],
                    ground_truth=gt,
                    latency_ms=per_rec_ms,
                    has_missing=item["has_missing"],
                    schema_valid=item["schema_valid"],
                    error_message=item["error"],
                )
            )
        self.db.commit()
        return version, total_ms, results
