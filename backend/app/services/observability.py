from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import numpy as np
from sqlalchemy.orm import Session

from app.core.exceptions import AutoGuardError
from app.db.models import DriftEvent, MonitoringWindow, PredictionRecord, RegisteredModel


def compute_reliability_score(
    *,
    error_rate: float,
    missing_rate: float,
    schema_error_rate: float,
    latency_p95: float,
    drift_psi: float,
    accuracy: Optional[float],
    avg_confidence: float,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Explainable composite Model Reliability Score (0-100).
    Uses a non-linear critical-failure cap so severe failures cannot hide behind an average.
    """
    w = weights or {
        "data_quality": 0.20,
        "drift": 0.25,
        "performance": 0.25,
        "latency": 0.10,
        "error_rate": 0.10,
        "stability": 0.10,
    }

    data_quality_score = max(0.0, 100.0 * (1.0 - min(1.0, missing_rate * 2.0 + schema_error_rate * 3.0)))
    drift_score = max(0.0, 100.0 * (1.0 - min(1.0, drift_psi / 0.6)))
    perf_score = (accuracy * 100.0) if accuracy is not None else max(40.0, avg_confidence * 100.0)
    latency_score = max(0.0, 100.0 * (1.0 - min(1.0, max(0.0, latency_p95 - 20.0) / 200.0)))
    err_score = max(0.0, 100.0 * (1.0 - min(1.0, error_rate * 5.0)))
    stability_score = max(0.0, min(100.0, avg_confidence * 100.0))

    weighted = (
        w["data_quality"] * data_quality_score
        + w["drift"] * drift_score
        + w["performance"] * perf_score
        + w["latency"] * latency_score
        + w["error_rate"] * err_score
        + w["stability"] * stability_score
    )

    # Critical failure cap: prevent masking severe single-dimension collapse
    min_dim = min(data_quality_score, drift_score, perf_score, err_score)
    if min_dim < 35.0:
        weighted = min(weighted, min_dim + 15.0)

    overall = round(max(0.0, min(100.0, weighted)), 2)
    return {
        "overall": overall,
        "weights": w,
        "components": {
            "data_quality": round(data_quality_score, 2),
            "drift": round(drift_score, 2),
            "performance": round(perf_score, 2),
            "latency": round(latency_score, 2),
            "error_rate": round(err_score, 2),
            "stability": round(stability_score, 2),
        },
        "critical_cap_applied": min_dim < 35.0,
    }


class ObservabilityService:
    def __init__(self, db: Session) -> None:
        self.db = db

    def compute_window(self, model_id: str, limit: int = 200, persist: bool = True) -> MonitoringWindow:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        preds = (
            self.db.query(PredictionRecord)
            .filter(PredictionRecord.model_id == model_id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(limit)
            .all()
        )

        if not preds:
            window = MonitoringWindow(
                model_id=model_id,
                prediction_count=0,
                reliability_score=100.0,
                score_breakdown=compute_reliability_score(
                    error_rate=0.0,
                    missing_rate=0.0,
                    schema_error_rate=0.0,
                    latency_p95=0.0,
                    drift_psi=0.0,
                    accuracy=None,
                    avg_confidence=1.0,
                ),
            )
            if persist:
                self.db.add(window)
                self.db.commit()
                self.db.refresh(window)
            return window

        n = len(preds)
        errors = sum(1 for p in preds if p.error_message is not None)
        missing = sum(1 for p in preds if p.has_missing)
        schema_err = sum(1 for p in preds if not p.schema_valid)
        latencies = np.array([p.latency_ms for p in preds], dtype=float)
        confs = [p.confidence for p in preds if p.confidence is not None]
        avg_conf = float(np.mean(confs)) if confs else 0.75

        labeled = [p for p in preds if p.ground_truth is not None and p.prediction is not None]
        accuracy = (
            float(np.mean([1.0 if round(p.prediction) == round(p.ground_truth) else 0.0 for p in labeled]))
            if labeled
            else None
        )

        latest_drift = (
            self.db.query(DriftEvent)
            .filter(DriftEvent.model_id == model_id)
            .order_by(DriftEvent.created_at.desc())
            .first()
        )
        drift_psi = latest_drift.score if latest_drift else 0.0

        t_start = min(p.created_at for p in preds)
        t_end = max(p.created_at for p in preds)
        elapsed_sec = max((t_end - t_start).total_seconds(), 1.0)
        throughput = round(n / elapsed_sec, 3)

        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        p99 = float(np.percentile(latencies, 99))

        breakdown = compute_reliability_score(
            error_rate=errors / n,
            missing_rate=missing / n,
            schema_error_rate=schema_err / n,
            latency_p95=p95,
            drift_psi=drift_psi,
            accuracy=accuracy,
            avg_confidence=avg_conf,
        )

        window = MonitoringWindow(
            model_id=model_id,
            window_start=t_start,
            window_end=t_end,
            prediction_count=n,
            throughput_rps=throughput,
            error_rate=round(errors / n, 4),
            missing_rate=round(missing / n, 4),
            schema_error_rate=round(schema_err / n, 4),
            latency_p50=round(p50, 3),
            latency_p95=round(p95, 3),
            latency_p99=round(p99, 3),
            avg_confidence=round(avg_conf, 4),
            accuracy=round(accuracy, 4) if accuracy is not None else None,
            reliability_score=breakdown["overall"],
            score_breakdown=breakdown,
        )
        if persist:
            self.db.add(window)
            self.db.commit()
            self.db.refresh(window)
        return window
