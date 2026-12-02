from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AutoGuardError
from app.db.models import EvaluationReport, ModelVersion, PromotionRequest, RegisteredModel, SystemSetting


class ChampionChallengerService:
    """Evaluates challengers against promotion gates and performs atomic promotion/rollback."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()

    def _get_gates(self) -> Dict[str, Any]:
        setting = self.db.query(SystemSetting).filter(SystemSetting.key == "promotion_gates").first()
        if setting and isinstance(setting.value_json, dict):
            return setting.value_json
        return {
            "min_accuracy": self.settings.MIN_PROMOTION_ACCURACY,
            "min_f1": self.settings.MIN_PROMOTION_F1,
            "max_latency_ms": self.settings.MAX_PROMOTION_LATENCY_MS,
            "require_non_regression": True,
        }

    def evaluate_challenger(self, model_id: str, challenger_version_id: str) -> Tuple[EvaluationReport, PromotionRequest]:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        challenger = self.db.query(ModelVersion).filter(ModelVersion.id == challenger_version_id, ModelVersion.model_id == model_id).first()
        if not challenger:
            raise AutoGuardError(status_code=404, code="CHALLENGER_NOT_FOUND", message="Challenger version not found")

        champion = self.db.query(ModelVersion).filter(ModelVersion.id == model.champion_version_id).first()
        if not champion:
            raise AutoGuardError(status_code=400, code="NO_CHAMPION", message="No champion version exists")

        gates = self._get_gates()
        c_metrics = challenger.metrics or {}
        p_metrics = champion.metrics or {}

        gate_details: List[Dict[str, Any]] = []
        if model.task_type == "classification":
            acc = float(c_metrics.get("accuracy", 0.0))
            f1 = float(c_metrics.get("f1", 0.0))
            p_acc = float(p_metrics.get("accuracy", 0.0))
            gate_details.append({
                "gate": "min_accuracy",
                "threshold": gates.get("min_accuracy", 0.80),
                "actual": acc,
                "passed": acc >= gates.get("min_accuracy", 0.80),
            })
            gate_details.append({
                "gate": "min_f1",
                "threshold": gates.get("min_f1", 0.78),
                "actual": f1,
                "passed": f1 >= gates.get("min_f1", 0.78),
            })
            if gates.get("require_non_regression", True):
                gate_details.append({
                    "gate": "non_regression_vs_champion",
                    "threshold": round(p_acc - 0.02, 4),
                    "actual": acc,
                    "passed": acc >= (p_acc - 0.02),
                })
        else:
            r2 = float(c_metrics.get("r2", 0.0))
            gate_details.append({"gate": "min_r2", "threshold": 0.5, "actual": r2, "passed": r2 >= 0.5})

        lat = float(c_metrics.get("latency_ms_per_sample", 0.0))
        gate_details.append({
            "gate": "max_latency_ms",
            "threshold": gates.get("max_latency_ms", 150.0),
            "actual": lat,
            "passed": lat <= gates.get("max_latency_ms", 150.0),
        })

        gates_passed = all(g["passed"] for g in gate_details)
        if not gates_passed:
            challenger.status = "rejected"

        comparison = {"champion": p_metrics, "challenger": c_metrics}
        summary = (
            f"Challenger {challenger.version} ({challenger.algorithm}) evaluated against Champion {champion.version}: "
            f"{'PASSED all gates' if gates_passed else 'FAILED promotion gates'}."
        )

        report = EvaluationReport(
            model_id=model_id,
            champion_version_id=champion.id,
            challenger_version_id=challenger.id,
            comparison_json=comparison,
            gates_passed=gates_passed,
            gate_details=gate_details,
            summary=summary,
        )
        self.db.add(report)

        promo_req = PromotionRequest(
            model_id=model_id,
            challenger_version_id=challenger.id,
            champion_version_id=champion.id,
            status="pending" if gates_passed else "rejected",
            gates_passed=gates_passed,
            requested_by="autoguard-evaluator",
            reason=summary,
        )
        self.db.add(promo_req)
        self.db.commit()
        self.db.refresh(report)
        self.db.refresh(promo_req)
        return report, promo_req

    def approve_promotion(self, promotion_id: str, reviewer: str, reason: str = "") -> PromotionRequest:
        req = self.db.query(PromotionRequest).filter(PromotionRequest.id == promotion_id).first()
        if not req:
            raise AutoGuardError(status_code=404, code="PROMOTION_NOT_FOUND", message="Promotion request not found")
        if not req.gates_passed:
            raise AutoGuardError(status_code=400, code="GATES_FAILED", message="Cannot promote a challenger that failed mandatory validation gates")
        if req.status != "pending":
            raise AutoGuardError(status_code=400, code="INVALID_STATE", message=f"Promotion request is already '{req.status}'")

        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == req.model_id).first()
        challenger = self.db.query(ModelVersion).filter(ModelVersion.id == req.challenger_version_id).first()
        old_champ = self.db.query(ModelVersion).filter(ModelVersion.id == model.champion_version_id).first() if model.champion_version_id else None

        if old_champ:
            old_champ.status = "archived"
        challenger.status = "champion"
        model.champion_version_id = challenger.id

        req.status = "approved"
        req.reviewed_by = reviewer
        req.reason = reason or req.reason
        req.reviewed_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(req)
        return req

    def reject_promotion(self, promotion_id: str, reviewer: str, reason: str = "") -> PromotionRequest:
        req = self.db.query(PromotionRequest).filter(PromotionRequest.id == promotion_id).first()
        if not req:
            raise AutoGuardError(status_code=404, code="PROMOTION_NOT_FOUND", message="Promotion request not found")
        if req.status != "pending":
            raise AutoGuardError(status_code=400, code="INVALID_STATE", message=f"Promotion request is already '{req.status}'")

        challenger = self.db.query(ModelVersion).filter(ModelVersion.id == req.challenger_version_id).first()
        if challenger:
            challenger.status = "rejected"
        req.status = "rejected"
        req.reviewed_by = reviewer
        req.reason = reason or "Rejected by human reviewer"
        req.reviewed_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(req)
        return req

    def rollback(self, model_id: str, target_version_id: Optional[str], actor: str, reason: str) -> ModelVersion:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        if target_version_id:
            target = self.db.query(ModelVersion).filter(ModelVersion.id == target_version_id, ModelVersion.model_id == model_id).first()
        else:
            target = (
                self.db.query(ModelVersion)
                .filter(ModelVersion.model_id == model_id, ModelVersion.status == "archived")
                .order_by(ModelVersion.created_at.desc())
                .first()
            )
        if not target:
            raise AutoGuardError(status_code=404, code="NO_ROLLBACK_TARGET", message="No previous stable version available for rollback")

        current_champ = self.db.query(ModelVersion).filter(ModelVersion.id == model.champion_version_id).first() if model.champion_version_id else None
        if current_champ and current_champ.id != target.id:
            current_champ.status = "archived"
        target.status = "champion"
        model.champion_version_id = target.id
        self.db.commit()
        self.db.refresh(target)
        return target
