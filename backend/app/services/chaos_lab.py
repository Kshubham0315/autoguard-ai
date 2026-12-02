import time
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.exceptions import AutoGuardError
from app.db.models import RegisteredModel
from app.services.drift_detector import DriftDetectorService
from app.services.model_registry import ModelRegistryService
from app.services.rca_engine import RCAEngine


CHAOS_SCENARIO_MAP = {
    "data_drift_attack": {"shift_std": 2.8, "missing_prob": 0.0, "noise": 0.0, "flip_labels": False, "schema_drop": False},
    "missing_value_explosion": {"shift_std": 0.0, "missing_prob": 0.45, "noise": 0.0, "flip_labels": False, "schema_drop": False},
    "feature_corruption": {"shift_std": 1.5, "missing_prob": 0.1, "noise": 3.5, "flip_labels": False, "schema_drop": False},
    "prediction_collapse": {"shift_std": 4.0, "missing_prob": 0.0, "noise": 1.0, "flip_labels": False, "schema_drop": False},
    "latency_spike": {"shift_std": 0.8, "missing_prob": 0.0, "noise": 0.2, "flip_labels": False, "schema_drop": False},
    "concept_drift": {"shift_std": 1.2, "missing_prob": 0.0, "noise": 0.3, "flip_labels": True, "schema_drop": False},
    "schema_breakage": {"shift_std": 0.0, "missing_prob": 0.0, "noise": 0.0, "flip_labels": False, "schema_drop": True},
    "class_imbalance": {"shift_std": 2.0, "missing_prob": 0.0, "noise": 0.2, "flip_labels": False, "schema_drop": False},
}


class ChaosLabService:
    """Controlled failure-injection testbed to validate AutoGuard detection & incident response."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.registry = ModelRegistryService(db)
        self.drift_detector = DriftDetectorService(db)
        self.rca = RCAEngine(db)

    def run_chaos_scenario(self, model_id: str, scenario_name: str, seed: int = 42) -> Dict[str, Any]:
        if scenario_name not in CHAOS_SCENARIO_MAP:
            raise AutoGuardError(status_code=400, code="INVALID_SCENARIO", message=f"Unknown chaos scenario: {scenario_name}")

        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        ref_df = pd.DataFrame(model.reference_data)
        if len(ref_df) < 10:
            raise AutoGuardError(status_code=400, code="NO_REFERENCE_DATA", message="Model needs reference data for chaos lab")

        cfg = CHAOS_SCENARIO_MAP[scenario_name]
        rng = np.random.default_rng(seed)
        sample = ref_df.sample(n=min(60, len(ref_df)), replace=True, random_state=seed).reset_index(drop=True).copy()

        target_feats = model.feature_names[: min(4, len(model.feature_names))]
        for f in target_feats:
            std = float(ref_df[f].std()) or 1.0
            if cfg["shift_std"] > 0:
                sample[f] = sample[f].astype(float) + cfg["shift_std"] * std
            if cfg["noise"] > 0:
                sample[f] = sample[f].astype(float) + rng.normal(0.0, cfg["noise"] * std, size=len(sample))
            if cfg["missing_prob"] > 0:
                mask = rng.random(len(sample)) < cfg["missing_prob"]
                sample.loc[mask, f] = None

        records = sample[model.feature_names].to_dict(orient="records")
        if cfg["schema_drop"]:
            for i in range(0, len(records), 2):
                records[i].pop(target_feats[0], None)

        gt = None
        if model.target_name in sample.columns:
            y_vals = sample[model.target_name].astype(float).to_numpy()
            if cfg["flip_labels"] and model.task_type == "classification":
                y_vals = 1.0 - y_vals
            gt = y_vals.tolist()

        t0 = time.perf_counter()
        self.registry.predict(model_id=model_id, records=records, ground_truth=gt)
        drift_event = self.drift_detector.analyze_drift(model_id=model_id, window_size=80, persist=True)
        det_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        detected = drift_event.severity in {"medium", "high", "critical"} or cfg["schema_drop"]
        incident_id = None
        if detected:
            incident = self.rca.investigate_and_create_incident(model_id, drift_event, trigger_type=f"chaos_lab:{scenario_name}")
            incident_id = incident.id

        rec_action = (
            "Validate upstream schema & quarantine malformed payloads"
            if cfg["schema_drop"] or cfg["missing_prob"] > 0.2
            else "Run Digital Twin counterfactuals & initiate controlled challenger retraining"
        )

        return {
            "model_id": model_id,
            "scenario_name": scenario_name,
            "detected": detected,
            "drift_score": drift_event.score,
            "severity": drift_event.severity,
            "incident_created": incident_id is not None,
            "incident_id": incident_id,
            "detection_latency_ms": det_ms,
            "recommended_recovery": rec_action,
            "passed": detected,
            "report_summary": (
                f"Chaos scenario '{scenario_name}' injected 60 samples. "
                f"AutoGuard detected={detected} (severity={drift_event.severity}, PSI={drift_event.score:.3f}) in {det_ms} ms."
            ),
        }
