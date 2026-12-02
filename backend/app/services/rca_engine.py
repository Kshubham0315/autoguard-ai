from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import shap
from sqlalchemy.orm import Session

from app.core.exceptions import AutoGuardError
from app.core.logging import get_logger
from app.db.models import DriftEvent, Incident, ModelVersion, PredictionRecord, RegisteredModel, RootCauseHypothesis
from app.services.model_registry import ModelRegistryService

logger = get_logger(__name__)


class RCAEngine:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.registry = ModelRegistryService(db)

    def _compute_shap_summary(self, model: RegisteredModel, cur_df: pd.DataFrame) -> Dict[str, float]:
        if not model.champion_version_id or len(cur_df) == 0:
            return {}
        version = self.db.query(ModelVersion).filter(ModelVersion.id == model.champion_version_id).first()
        if not version:
            return {}
        try:
            pipeline = self.registry.load_version_artifact(version)
            X_raw = cur_df[model.feature_names].apply(pd.to_numeric, errors="coerce").head(40)
            X_trans = pipeline[:-1].transform(X_raw)
            estimator = pipeline[-1]
            if hasattr(estimator, "estimators_") or estimator.__class__.__name__.startswith("XGB"):
                explainer = shap.TreeExplainer(estimator)
                shap_vals = explainer.shap_values(X_trans)
                if isinstance(shap_vals, list):
                    arr = np.abs(np.array(shap_vals)).mean(axis=0).mean(axis=0)
                elif getattr(shap_vals, "ndim", 2) == 3:
                    arr = np.abs(shap_vals).mean(axis=(0, 2))
                else:
                    arr = np.abs(shap_vals).mean(axis=0)
                return {f: round(float(v), 4) for f, v in zip(model.feature_names, arr)}
            elif hasattr(estimator, "coef_"):
                coefs = np.abs(estimator.coef_).mean(axis=0) if estimator.coef_.ndim > 1 else np.abs(estimator.coef_)
                return {f: round(float(v), 4) for f, v in zip(model.feature_names, coefs)}
        except Exception as exc:
            logger.warning(f"SHAP attribution fallback triggered: {exc}")
        return {}

    def investigate_and_create_incident(
        self,
        model_id: str,
        drift_event: DriftEvent,
        trigger_type: str = "drift_detector",
    ) -> Incident:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        preds = (
            self.db.query(PredictionRecord)
            .filter(PredictionRecord.model_id == model_id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(200)
            .all()
        )
        cur_df = pd.DataFrame([p.features_json for p in preds]) if preds else pd.DataFrame()
        shap_importance = self._compute_shap_summary(model, cur_df) if len(cur_df) > 0 else {}

        feature_stats = {
            k: v for k, v in drift_event.feature_drifts.items() if not k.startswith("_") and isinstance(v, dict)
        }
        sorted_feats = sorted(feature_stats.items(), key=lambda x: x[1].get("psi", 0.0), reverse=True)
        suspicious = [k for k, v in sorted_feats if v.get("practically_significant")][:6]
        if not suspicious and sorted_feats:
            suspicious = [k for k, _ in sorted_feats[:3]]

        meta = drift_event.feature_drifts.get("_meta", {})
        missing_rate = sum(1 for p in preds if p.has_missing) / max(len(preds), 1)
        schema_err_rate = sum(1 for p in preds if not p.schema_valid) / max(len(preds), 1)
        anomaly_rate = meta.get("anomaly_rate", 0.0)
        recent_acc = meta.get("recent_accuracy")

        now_iso = datetime.now(timezone.utc).isoformat()
        timeline = [
            {"timestamp": now_iso, "stage": "DETECT", "detail": f"{drift_event.drift_type} detected (score={drift_event.score:.3f}, severity={drift_event.severity})"},
            {"timestamp": now_iso, "stage": "INVESTIGATE", "detail": f"RCA Engine analyzed {len(preds)} predictions and {len(suspicious)} suspicious features."},
        ]

        hypotheses_data: List[Dict[str, Any]] = []
        if schema_err_rate > 0.05 or missing_rate > 0.10:
            hypotheses_data.append({
                "hypothesis": "Upstream data pipeline schema breakage or missing-value surge affecting input completeness.",
                "evidence": {"missing_rate": round(missing_rate, 4), "schema_error_rate": round(schema_err_rate, 4)},
                "confidence": 0.84,
                "uncertainty_note": "Observed input quality degradation correlates with prediction instability; upstream ETL logs should be verified before assuming model failure.",
                "recommended_action": "Validate upstream feature ingestion pipeline and enable imputation/schema guardrails.",
            })

        if suspicious:
            top_feat = suspicious[0]
            top_stats = feature_stats.get(top_feat, {})
            hypotheses_data.append({
                "hypothesis": f"Covariate shift in high-impact feature(s) ({', '.join(suspicious[:3])}) altering the decision boundary.",
                "evidence": {
                    "top_feature": top_feat,
                    "psi": top_stats.get("psi"),
                    "ks_p_value": top_stats.get("ks_p_value"),
                    "ref_mean": top_stats.get("ref_mean"),
                    "cur_mean": top_stats.get("cur_mean"),
                    "shap_importance": shap_importance.get(top_feat),
                },
                "confidence": 0.76,
                "uncertainty_note": "Statistical distribution shift is an association, not proven causation of label degradation without ground truth labels.",
                "recommended_action": "Run Digital Twin counterfactual simulation and evaluate retraining on recent labeled data.",
            })

        if recent_acc is not None and recent_acc < 0.82:
            hypotheses_data.append({
                "hypothesis": "Concept drift: relationship between input features and target labels has shifted.",
                "evidence": {"observed_accuracy": recent_acc, "anomaly_rate": anomaly_rate},
                "confidence": 0.81,
                "uncertainty_note": "Based on available labeled window; verify label delay or labeling noise.",
                "recommended_action": "Initiate controlled challenger retraining with recent labeled samples and validate against promotion gates.",
            })

        if not hypotheses_data:
            hypotheses_data.append({
                "hypothesis": "Transient multivariate anomaly or natural sampling variance.",
                "evidence": {"anomaly_rate": anomaly_rate, "max_psi": drift_event.score},
                "confidence": 0.52,
                "uncertainty_note": "Low practical significance; monitor over an extended window before retraining.",
                "recommended_action": "Increase monitoring frequency and observe next window.",
            })

        title = f"[{drift_event.severity.upper()}] {drift_event.drift_type.replace('_', ' ').title()} on {model.name}"
        report_md = self._build_report_markdown(model, drift_event, suspicious, hypotheses_data, shap_importance)

        incident = Incident(
            model_id=model.id,
            version_id=model.champion_version_id,
            title=title,
            severity=drift_event.severity if drift_event.severity != "none" else "low",
            status="investigating",
            trigger_type=trigger_type,
            summary=drift_event.summary,
            suspicious_features=suspicious,
            evidence_json={"drift_event_id": drift_event.id, "shap_importance": shap_importance, "meta": meta},
            timeline_json=timeline,
            report_markdown=report_md,
        )
        self.db.add(incident)
        self.db.flush()

        for h in hypotheses_data:
            self.db.add(
                RootCauseHypothesis(
                    incident_id=incident.id,
                    hypothesis=h["hypothesis"],
                    evidence_json=h["evidence"],
                    confidence=h["confidence"],
                    uncertainty_note=h["uncertainty_note"],
                    recommended_action=h["recommended_action"],
                )
            )
        self.db.commit()
        self.db.refresh(incident)
        return incident

    def _build_report_markdown(
        self,
        model: RegisteredModel,
        drift_event: DriftEvent,
        suspicious: List[str],
        hypotheses: List[Dict[str, Any]],
        shap_importance: Dict[str, float],
    ) -> str:
        lines = [
            f"# Incident Investigation Report: {model.name}",
            f"- **Severity:** {drift_event.severity.upper()}",
            f"- **Drift Type:** {drift_event.drift_type}",
            f"- **Detector:** {drift_event.detector_name}",
            f"- **Max PSI:** {drift_event.score:.4f} | **Min KS p-value:** {drift_event.p_value}",
            f"- **Suspicious Features:** {', '.join(suspicious) or 'None'}",
            "",
            "## Competing Root Cause Hypotheses",
        ]
        for i, h in enumerate(hypotheses, start=1):
            lines.append(f"### {i}. {h['hypothesis']} (Confidence: {h['confidence']:.0%})")
            lines.append(f"- **Evidence:** `{h['evidence']}`")
            lines.append(f"- **Uncertainty:** {h['uncertainty_note']}")
            lines.append(f"- **Recommended Action:** {h['recommended_action']}")
        if shap_importance:
            top_shap = sorted(shap_importance.items(), key=lambda x: x[1], reverse=True)[:5]
            lines.append("")
            lines.append("## Top SHAP Feature Attributions")
            for f, val in top_shap:
                lines.append(f"- `{f}`: {val:.4f}")
        return "\n".join(lines)
