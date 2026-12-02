from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AutoGuardError
from app.db.models import ModelVersion, PredictionRecord, RegisteredModel, TrainingRun
from app.services.model_registry import (
    build_estimator,
    compute_sha256,
    evaluate_pipeline,
    log_to_mlflow,
)


class RetrainingService:
    """Autonomous, leakage-free challenger retraining pipeline with MLflow tracking."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()

    def retrain_challenger(
        self,
        *,
        model_id: str,
        algorithm: str = "xgboost",
        incident_id: Optional[str] = None,
        use_recent_predictions: bool = True,
        seed: int = 42,
    ) -> TrainingRun:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        ref_df = pd.DataFrame(model.reference_data)
        if len(ref_df) < 20:
            raise AutoGuardError(status_code=400, code="INSUFFICIENT_DATA", message="Insufficient reference data for retraining")

        combined_df = ref_df.copy()
        if use_recent_predictions:
            labeled_preds = (
                self.db.query(PredictionRecord)
                .filter(
                    PredictionRecord.model_id == model_id,
                    PredictionRecord.schema_valid == True,  # noqa: E712
                    PredictionRecord.ground_truth.isnot(None),
                )
                .order_by(PredictionRecord.created_at.desc())
                .limit(300)
                .all()
            )
            if labeled_preds:
                recent_rows = []
                for p in labeled_preds:
                    row = dict(p.features_json)
                    row[model.target_name] = p.ground_truth
                    recent_rows.append(row)
                combined_df = pd.concat([combined_df, pd.DataFrame(recent_rows)], ignore_index=True)

        X = combined_df[model.feature_names].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(combined_df[model.target_name], errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]

        if len(X) < 20:
            run = TrainingRun(
                model_id=model_id,
                incident_id=incident_id,
                algorithm=algorithm,
                status="failed",
                dataset_rows=len(X),
                error_message="Fewer than 20 valid labeled rows available.",
            )
            self.db.add(run)
            self.db.commit()
            self.db.refresh(run)
            return run

        stratify = y if (model.task_type == "classification" and y.nunique() >= 2 and y.value_counts().min() >= 2) else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=stratify)

        try:
            pipeline = build_estimator(algorithm, model.task_type, seed=seed)
            pipeline.fit(X_train, y_train)
            metrics = evaluate_pipeline(pipeline, X_test, y_test, model.task_type)

            existing_count = self.db.query(ModelVersion).filter(ModelVersion.model_id == model_id).count()
            version_str = f"v1.{existing_count}.0"

            artifacts_root = Path(self.settings.ARTIFACTS_DIR).resolve()
            model_dir = artifacts_root / model.id
            model_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = model_dir / f"{version_str}.joblib"
            joblib.dump(pipeline, artifact_path)
            sha256 = compute_sha256(artifact_path)

            mlflow_run_id = log_to_mlflow(
                model.name,
                version_str,
                algorithm,
                metrics,
                {"seed": seed, "train_rows": len(X_train), "incident_id": incident_id or "manual"},
            )

            challenger = ModelVersion(
                model_id=model.id,
                version=version_str,
                algorithm=algorithm,
                artifact_path=str(artifact_path),
                artifact_sha256=sha256,
                mlflow_run_id=mlflow_run_id,
                status="challenger",
                metrics=metrics,
                training_metadata={"seed": seed, "train_rows": len(X_train), "test_rows": len(X_test), "incident_id": incident_id},
            )
            self.db.add(challenger)
            self.db.flush()

            run = TrainingRun(
                model_id=model.id,
                incident_id=incident_id,
                algorithm=algorithm,
                status="completed",
                mlflow_run_id=mlflow_run_id,
                dataset_rows=len(X),
                split_config={"test_size": 0.25, "seed": seed, "stratified": stratify is not None},
                metrics=metrics,
                challenger_version_id=challenger.id,
            )
            self.db.add(run)
            self.db.commit()
            self.db.refresh(run)
            return run
        except Exception as exc:
            run = TrainingRun(
                model_id=model.id,
                incident_id=incident_id,
                algorithm=algorithm,
                status="failed",
                dataset_rows=len(X),
                error_message=str(exc),
            )
            self.db.add(run)
            self.db.commit()
            self.db.refresh(run)
            return run
