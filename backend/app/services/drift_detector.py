from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.ensemble import IsolationForest
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AutoGuardError
from app.db.models import DriftEvent, PredictionRecord, RegisteredModel


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) with quantile binning and epsilon smoothing."""
    if len(reference) < 5 or len(current) < 5:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(len(reference), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(current), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 4)


def compute_jsd(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Jensen-Shannon Divergence (bounded in [0, 1] with base-2 log)."""
    if len(reference) < 5 or len(current) < 5:
        return 0.0
    combined_min = min(float(np.min(reference)), float(np.min(current)))
    combined_max = max(float(np.max(reference)), float(np.max(current)))
    if combined_min == combined_max:
        return 0.0
    edges = np.linspace(combined_min, combined_max, bins + 1)
    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)
    eps = 1e-6
    p = (ref_hist + eps) / np.sum(ref_hist + eps)
    q = (cur_hist + eps) / np.sum(cur_hist + eps)
    jsd = float(jensenshannon(p, q, base=2) ** 2)
    return round(max(jsd, 0.0), 4)


def detect_page_hinkley(values: np.ndarray, delta: float = 0.005, threshold: float = 0.15) -> Dict[str, Any]:
    """Page-Hinkley sequential change-point detector for gradual drift."""
    if len(values) < 15:
        return {"drift_detected": False, "max_ph": 0.0}
    mean = 0.0
    cum_sum = 0.0
    min_cum = 0.0
    max_ph = 0.0
    for i, x in enumerate(values, start=1):
        mean = mean + (x - mean) / i
        cum_sum += (x - mean - delta)
        min_cum = min(min_cum, cum_sum)
        ph = cum_sum - min_cum
        if ph > max_ph:
            max_ph = ph
    return {"drift_detected": bool(max_ph > threshold), "max_ph": round(float(max_ph), 4)}


def detect_adwin_simple(values: np.ndarray, min_window: int = 15, delta: float = 0.12) -> Dict[str, Any]:
    """Lightweight ADWIN-style adaptive two-window mean shift check."""
    if len(values) < min_window * 2:
        return {"drift_detected": False, "max_mean_diff": 0.0}
    max_diff = 0.0
    for split in range(min_window, len(values) - min_window + 1, max(1, len(values) // 10)):
        w0 = values[:split]
        w1 = values[split:]
        diff = abs(float(np.mean(w1)) - float(np.mean(w0)))
        if diff > max_diff:
            max_diff = diff
    return {"drift_detected": bool(max_diff > delta), "max_mean_diff": round(float(max_diff), 4)}


class DriftDetectorService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()

    def analyze_drift(self, model_id: str, window_size: int = 200, persist: bool = True) -> DriftEvent:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        ref_df = pd.DataFrame(model.reference_data)
        preds = (
            self.db.query(PredictionRecord)
            .filter(PredictionRecord.model_id == model_id, PredictionRecord.schema_valid == True)  # noqa: E712
            .order_by(PredictionRecord.created_at.desc())
            .limit(window_size)
            .all()
        )
        if len(preds) < 10 or len(ref_df) < 10:
            event = DriftEvent(
                model_id=model_id,
                drift_type="data_drift",
                detector_name="PSI+KS+JSD+IsolationForest",
                severity="none",
                score=0.0,
                p_value=1.0,
                is_statistically_significant=False,
                is_practically_significant=False,
                feature_drifts={},
                summary="Insufficient samples for statistical drift detection (need >= 10 valid predictions).",
            )
            if persist:
                self.db.add(event)
                self.db.commit()
                self.db.refresh(event)
            return event

        cur_records = [p.features_json for p in reversed(preds)]
        cur_df = pd.DataFrame(cur_records)

        feature_drifts: Dict[str, Any] = {}
        psi_scores: List[float] = []
        jsd_scores: List[float] = []
        min_p = 1.0
        drifted_features: List[str] = []

        for col in model.feature_names:
            ref_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy() if col in ref_df.columns else np.array([])
            cur_vals = pd.to_numeric(cur_df[col], errors="coerce").dropna().to_numpy() if col in cur_df.columns else np.array([])
            if len(ref_vals) < 5 or len(cur_vals) < 5:
                continue
            psi = compute_psi(ref_vals, cur_vals)
            jsd = compute_jsd(ref_vals, cur_vals)
            ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
            stat_sig = bool(ks_p < self.settings.DRIFT_KS_ALPHA)
            prac_sig = bool(psi >= self.settings.DRIFT_PSI_THRESHOLD or jsd >= self.settings.DRIFT_JSD_THRESHOLD)
            if prac_sig:
                drifted_features.append(col)
            psi_scores.append(psi)
            jsd_scores.append(jsd)
            min_p = min(min_p, float(ks_p))
            feature_drifts[col] = {
                "psi": psi,
                "jsd": jsd,
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 6),
                "statistically_significant": stat_sig,
                "practically_significant": prac_sig,
                "ref_mean": round(float(np.mean(ref_vals)), 4),
                "cur_mean": round(float(np.mean(cur_vals)), 4),
                "ref_std": round(float(np.std(ref_vals)), 4),
                "cur_std": round(float(np.std(cur_vals)), 4),
            }

        # Multivariate anomaly detection
        ref_num = ref_df[model.feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        cur_num = cur_df[model.feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        iso = IsolationForest(contamination=0.05, random_state=42)
        iso.fit(ref_num)
        cur_anomalies = iso.predict(cur_num)
        anomaly_rate = float(np.mean(cur_anomalies == -1))

        # Sequential drift on confidence
        confs = np.array([p.confidence for p in reversed(preds) if p.confidence is not None], dtype=float)
        adwin_res = detect_adwin_simple(confs) if len(confs) >= 30 else {"drift_detected": False, "max_mean_diff": 0.0}
        ph_res = detect_page_hinkley(1.0 - confs) if len(confs) >= 15 else {"drift_detected": False, "max_ph": 0.0}

        # Concept drift check when ground truth is present
        labeled = [p for p in preds if p.ground_truth is not None and p.prediction is not None]
        concept_drift_detected = False
        recent_acc = None
        if len(labeled) >= 15:
            correct = [1.0 if round(p.prediction) == round(p.ground_truth) else 0.0 for p in labeled]
            recent_acc = float(np.mean(correct))
            if recent_acc < self.settings.MIN_PROMOTION_ACCURACY:
                concept_drift_detected = True

        max_psi = max(psi_scores) if psi_scores else 0.0
        avg_psi = float(np.mean(psi_scores)) if psi_scores else 0.0

        stat_sig_overall = min_p < self.settings.DRIFT_KS_ALPHA
        prac_sig_overall = bool(
            max_psi >= self.settings.DRIFT_PSI_THRESHOLD
            or anomaly_rate >= 0.20
            or concept_drift_detected
        )

        if concept_drift_detected or max_psi >= 0.50 or anomaly_rate >= 0.35:
            severity = "critical"
        elif max_psi >= 0.30 or anomaly_rate >= 0.25 or len(drifted_features) >= 3:
            severity = "high"
        elif prac_sig_overall or adwin_res["drift_detected"]:
            severity = "medium"
        elif stat_sig_overall:
            severity = "low"
        else:
            severity = "none"

        drift_type = "concept_drift" if concept_drift_detected else ("multivariate" if anomaly_rate >= 0.25 else "data_drift")
        summary = (
            f"Analyzed {len(preds)} predictions. Max PSI={max_psi:.3f}, Avg PSI={avg_psi:.3f}, "
            f"Anomaly rate={anomaly_rate:.1%}, Drifted features={len(drifted_features)} ({', '.join(drifted_features[:5]) or 'none'}). "
            f"Statistical sig={stat_sig_overall}, Practical sig={prac_sig_overall}."
        )
        if recent_acc is not None:
            summary += f" Labeled accuracy={recent_acc:.1%}."

        feature_drifts["_meta"] = {
            "anomaly_rate": round(anomaly_rate, 4),
            "adwin": adwin_res,
            "page_hinkley": ph_res,
            "recent_accuracy": round(recent_acc, 4) if recent_acc is not None else None,
            "drifted_features": drifted_features,
        }

        event = DriftEvent(
            model_id=model_id,
            drift_type=drift_type,
            detector_name="PSI+KS+JSD+ADWIN+PageHinkley+IsolationForest",
            severity=severity,
            score=round(max_psi, 4),
            p_value=round(min_p, 6),
            is_statistically_significant=stat_sig_overall,
            is_practically_significant=prac_sig_overall,
            feature_drifts=feature_drifts,
            summary=summary,
        )
        if persist:
            self.db.add(event)
            self.db.commit()
            self.db.refresh(event)
        return event
