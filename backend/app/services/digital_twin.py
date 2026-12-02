import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sqlalchemy.orm import Session

from app.core.exceptions import AutoGuardError
from app.db.models import ModelVersion, RegisteredModel, SimulationExperiment
from app.services.drift_detector import compute_psi
from app.services.model_registry import ModelRegistryService


class DigitalTwinService:
    """Controlled what-if simulation environment that never mutates production data or champion models."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.registry = ModelRegistryService(db)

    def run_simulation(
        self,
        *,
        model_id: str,
        name: str,
        scenario_type: str,
        magnitude: float = 0.2,
        target_features: Optional[List[str]] = None,
        sample_size: int = 200,
        seed: int = 42,
    ) -> SimulationExperiment:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")
        if not model.champion_version_id:
            raise AutoGuardError(status_code=400, code="NO_CHAMPION", message="Model has no champion version")

        version = self.db.query(ModelVersion).filter(ModelVersion.id == model.champion_version_id).first()
        pipeline = self.registry.load_version_artifact(version)

        ref_df = pd.DataFrame(model.reference_data)
        if len(ref_df) == 0:
            raise AutoGuardError(status_code=400, code="NO_REFERENCE_DATA", message="Model has no reference data")

        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ref_df), size=min(sample_size, len(ref_df)), replace=True)
        base_df = ref_df.iloc[idx].reset_index(drop=True).copy()
        sim_df = base_df.copy()

        feats = target_features or model.feature_names[: min(4, len(model.feature_names))]
        feats = [f for f in feats if f in model.feature_names]

        extra_latency_ms = 0.0
        schema_errors = 0

        if scenario_type == "feature_shift":
            for f in feats:
                std = float(base_df[f].std()) or 1.0
                sim_df[f] = sim_df[f].astype(float) + magnitude * std * 2.5
        elif scenario_type == "missing_values":
            for f in feats:
                mask = rng.random(len(sim_df)) < min(0.8, magnitude)
                sim_df.loc[mask, f] = np.nan
        elif scenario_type == "outliers":
            for f in feats:
                std = float(base_df[f].std()) or 1.0
                mask = rng.random(len(sim_df)) < 0.25
                sim_df.loc[mask, f] = sim_df.loc[mask, f].astype(float) + (5.0 * magnitude * std)
        elif scenario_type == "latency_spike":
            extra_latency_ms = round(80.0 * magnitude, 2)
        elif scenario_type == "class_imbalance":
            if model.target_name in sim_df.columns:
                vals = sim_df[model.target_name].unique()
                if len(vals) >= 2:
                    maj = sim_df[sim_df[model.target_name] == vals[0]]
                    if len(maj) > 0:
                        sim_df = maj.sample(n=len(sim_df), replace=True, random_state=seed).reset_index(drop=True)
        elif scenario_type == "schema_breakage":
            schema_errors = int(len(sim_df) * min(0.5, magnitude))
            if feats:
                sim_df.loc[: max(0, schema_errors - 1), feats[0]] = np.nan
        elif scenario_type == "noisy_inputs":
            for f in feats:
                std = float(base_df[f].std()) or 1.0
                sim_df[f] = sim_df[f].astype(float) + rng.normal(0.0, magnitude * std, size=len(sim_df))
        elif scenario_type == "concept_drift":
            for f in feats:
                std = float(base_df[f].std()) or 1.0
                sim_df[f] = sim_df[f].astype(float) - magnitude * std * 1.5
            if model.target_name in sim_df.columns and model.task_type == "classification":
                flip_mask = rng.random(len(sim_df)) < min(0.45, magnitude * 0.6)
                sim_df.loc[flip_mask, model.target_name] = 1 - sim_df.loc[flip_mask, model.target_name].astype(int)

        X_base = base_df[model.feature_names].apply(pd.to_numeric, errors="coerce")
        X_sim = sim_df[model.feature_names].apply(pd.to_numeric, errors="coerce")

        t0 = time.perf_counter()
        base_preds = pipeline.predict(X_base)
        base_lat = ((time.perf_counter() - t0) * 1000.0) / max(len(X_base), 1)

        t1 = time.perf_counter()
        sim_preds = pipeline.predict(X_sim)
        sim_lat = (((time.perf_counter() - t1) * 1000.0) / max(len(X_sim), 1)) + extra_latency_ms

        base_conf = float(np.mean(np.max(pipeline.predict_proba(X_base), axis=1))) if hasattr(pipeline, "predict_proba") else 0.85
        sim_conf = float(np.mean(np.max(pipeline.predict_proba(X_sim), axis=1))) if hasattr(pipeline, "predict_proba") else 0.75

        base_acc = None
        sim_acc = None
        if model.target_name in base_df.columns and model.task_type == "classification":
            base_acc = float(accuracy_score(base_df[model.target_name], base_preds))
            sim_acc = float(accuracy_score(sim_df[model.target_name], sim_preds))

        psi_list = [
            compute_psi(X_base[f].dropna().to_numpy(), X_sim[f].dropna().to_numpy())
            for f in model.feature_names
            if len(X_sim[f].dropna()) >= 5
        ]
        max_psi = max(psi_list) if psi_list else 0.0

        pred_shift = float(np.mean(base_preds != sim_preds)) if model.task_type == "classification" else float(np.mean(np.abs(base_preds - sim_preds)))

        baseline_metrics = {
            "accuracy": round(base_acc, 4) if base_acc is not None else None,
            "avg_confidence": round(base_conf, 4),
            "latency_ms": round(base_lat, 3),
            "positive_rate": round(float(np.mean(base_preds)), 4),
        }
        simulated_metrics = {
            "accuracy": round(sim_acc, 4) if sim_acc is not None else None,
            "avg_confidence": round(sim_conf, 4),
            "latency_ms": round(sim_lat, 3),
            "positive_rate": round(float(np.mean(sim_preds)), 4),
            "drift_psi": round(max_psi, 4),
            "prediction_change_rate": round(pred_shift, 4),
            "schema_errors": schema_errors,
        }

        recovery_comparison = [
            {
                "strategy": "no_action",
                "estimated_accuracy": simulated_metrics["accuracy"],
                "estimated_drift_psi": simulated_metrics["drift_psi"],
                "risk": "high" if max_psi >= 0.25 else "medium",
                "note": "Baseline simulated degradation without intervention.",
            },
            {
                "strategy": "feature_robust_imputation_and_clipping",
                "estimated_accuracy": round(min(0.99, (sim_acc or 0.8) + 0.05), 4) if sim_acc is not None else None,
                "estimated_drift_psi": round(max_psi * 0.65, 4),
                "risk": "low",
                "note": "Reduces outlier/missingness impact via median imputation & winsorization.",
            },
            {
                "strategy": "retrain_challenger_on_recent_distribution",
                "estimated_accuracy": round(min(0.99, max(base_acc or 0.88, (sim_acc or 0.8) + 0.09)), 4) if sim_acc is not None else None,
                "estimated_drift_psi": round(max_psi * 0.25, 4),
                "risk": "medium",
                "note": "Adapts decision boundary to shifted distribution; requires promotion gate validation.",
            },
        ]

        impact_summary = (
            f"Scenario '{scenario_type}' (magnitude={magnitude}, seed={seed}): "
            f"Max PSI={max_psi:.3f}, Prediction change={pred_shift:.1%}, "
            f"Confidence {base_conf:.1%} -> {sim_conf:.1%}."
        )
        if base_acc is not None and sim_acc is not None:
            impact_summary += f" Accuracy {base_acc:.1%} -> {sim_acc:.1%}."

        exp = SimulationExperiment(
            model_id=model_id,
            name=name,
            scenario_type=scenario_type,
            seed=seed,
            config_json={"magnitude": magnitude, "target_features": feats, "sample_size": sample_size},
            baseline_metrics=baseline_metrics,
            simulated_metrics=simulated_metrics,
            recovery_comparison=recovery_comparison,
            impact_summary=impact_summary,
        )
        self.db.add(exp)
        self.db.commit()
        self.db.refresh(exp)
        return exp
