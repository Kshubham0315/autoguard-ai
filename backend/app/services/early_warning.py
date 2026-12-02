from typing import Any, Dict, List
import numpy as np
from sqlalchemy.orm import Session

from app.core.exceptions import AutoGuardError
from app.db.models import DriftEvent, MonitoringWindow, RegisteredModel


class EarlyWarningService:
    """Estimates future degradation risk from rolling monitoring windows and drift trends."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def predict_risk(self, model_id: str) -> Dict[str, Any]:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        windows = (
            self.db.query(MonitoringWindow)
            .filter(MonitoringWindow.model_id == model_id)
            .order_by(MonitoringWindow.created_at.asc())
            .limit(20)
            .all()
        )
        drifts = (
            self.db.query(DriftEvent)
            .filter(DriftEvent.model_id == model_id)
            .order_by(DriftEvent.created_at.asc())
            .limit(20)
            .all()
        )

        indicators: List[str] = []
        risk_factors: List[Dict[str, Any]] = []
        risk = 0.10

        if len(windows) >= 2:
            scores = np.array([w.reliability_score for w in windows], dtype=float)
            slope = float(scores[-1] - scores[0]) / max(len(scores) - 1, 1)
            if slope < -1.5:
                risk += 0.30
                indicators.append(f"Declining reliability score trend ({slope:.2f} pts/window)")
                risk_factors.append({"factor": "reliability_slope", "value": round(slope, 3), "contribution": 0.30})
            if windows[-1].missing_rate > 0.05:
                risk += 0.20
                indicators.append(f"Elevated missing value rate ({windows[-1].missing_rate:.1%})")
                risk_factors.append({"factor": "missing_rate", "value": windows[-1].missing_rate, "contribution": 0.20})
            if windows[-1].latency_p95 > 100.0:
                risk += 0.15
                indicators.append(f"High p95 latency ({windows[-1].latency_p95:.1f} ms)")
                risk_factors.append({"factor": "latency_p95", "value": windows[-1].latency_p95, "contribution": 0.15})

        if drifts:
            psi_vals = np.array([d.score for d in drifts], dtype=float)
            latest_psi = float(psi_vals[-1])
            if latest_psi >= 0.20:
                risk += 0.35
                indicators.append(f"Latest drift PSI={latest_psi:.3f} exceeds 0.20 threshold")
                risk_factors.append({"factor": "latest_psi", "value": latest_psi, "contribution": 0.35})
            elif len(psi_vals) >= 2 and psi_vals[-1] > psi_vals[0] + 0.05:
                risk += 0.20
                indicators.append("Upward drift trajectory across recent windows")
                risk_factors.append({"factor": "psi_trajectory", "value": round(float(psi_vals[-1] - psi_vals[0]), 3), "contribution": 0.20})

        risk = round(min(0.98, max(0.05, risk)), 3)
        if risk >= 0.70:
            level = "high"
            suggested = "Run Digital Twin simulation and prepare challenger retraining."
        elif risk >= 0.40:
            level = "medium"
            suggested = "Increase monitoring frequency and inspect top drifting features."
        else:
            level = "low"
            suggested = "Continue standard monitoring."

        confidence = round(min(0.92, 0.45 + 0.03 * (len(windows) + len(drifts))), 3)

        return {
            "model_id": model_id,
            "risk_score": risk,
            "risk_level": level,
            "confidence": confidence,
            "warning_indicators": indicators or ["No acute degradation trends detected."],
            "risk_factors": risk_factors,
            "suggested_action": suggested,
            "disclaimer": "Probabilistic risk estimate from historical monitoring windows; future degradation is not guaranteed.",
        }
