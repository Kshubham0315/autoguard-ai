from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AutoGuardError
from app.db.models import RecoveryAction, RegisteredModel, SystemSetting

ALLOWED_ACTIONS = {
    "no_action": "low",
    "increase_monitoring": "low",
    "create_investigation": "low",
    "trigger_retraining": "medium",
    "request_human_approval": "medium",
    "promote_challenger": "high",
    "rollback_champion": "high",
}


class RecoveryController:
    """
    Policy-driven Self-Healing Recovery Controller.
    Enforces operating modes (observe | assisted | autonomous), allowlists, cooldowns, idempotency, and emergency stop.
    """

    def __init__(self, db: Session) -> None:
        self.db = db
        self.settings = get_settings()

    def is_emergency_stop_active(self) -> bool:
        setting = self.db.query(SystemSetting).filter(SystemSetting.key == "emergency_stop").first()
        if setting and isinstance(setting.value_json, dict):
            return bool(setting.value_json.get("active", False))
        return self.settings.EMERGENCY_STOP

    def execute_policy_action(
        self,
        *,
        model_id: str,
        action_type: str,
        idempotency_key: str,
        incident_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        actor: str = "system",
    ) -> RecoveryAction:
        if action_type not in ALLOWED_ACTIONS:
            raise AutoGuardError(status_code=403, code="ACTION_NOT_ALLOWLISTED", message=f"Action '{action_type}' is not in allowlist")

        existing = self.db.query(RecoveryAction).filter(RecoveryAction.idempotency_key == idempotency_key).first()
        if existing:
            return existing

        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        mode = model.operating_mode
        risk_level = ALLOWED_ACTIONS[action_type]

        if self.is_emergency_stop_active() and action_type not in {"no_action", "create_investigation"}:
            action = RecoveryAction(
                model_id=model_id,
                incident_id=incident_id,
                action_type=action_type,
                mode=mode,
                risk_level=risk_level,
                status="blocked_emergency_stop",
                idempotency_key=idempotency_key,
                details_json=details or {},
                executed_by=actor,
            )
            self.db.add(action)
            self.db.commit()
            self.db.refresh(action)
            return action

        # Cooldown check for mutating actions
        if risk_level in {"medium", "high"}:
            cutoff = datetime.now(timezone.utc) - timedelta(seconds=self.settings.COOLDOWN_SECONDS)
            recent = (
                self.db.query(RecoveryAction)
                .filter(
                    RecoveryAction.model_id == model_id,
                    RecoveryAction.action_type == action_type,
                    RecoveryAction.status == "executed",
                    RecoveryAction.created_at >= cutoff,
                )
                .first()
            )
            if recent:
                action = RecoveryAction(
                    model_id=model_id,
                    incident_id=incident_id,
                    action_type=action_type,
                    mode=mode,
                    risk_level=risk_level,
                    status="skipped_cooldown",
                    idempotency_key=idempotency_key,
                    details_json={**(details or {}), "cooldown_seconds": self.settings.COOLDOWN_SECONDS},
                    executed_by=actor,
                )
                self.db.add(action)
                self.db.commit()
                self.db.refresh(action)
                return action

        if mode == "observe" and action_type not in {"no_action", "create_investigation"}:
            status = "blocked_observe_mode"
        elif mode == "assisted" and risk_level == "high":
            status = "pending_approval"
        else:
            status = "executed"

        action = RecoveryAction(
            model_id=model_id,
            incident_id=incident_id,
            action_type=action_type,
            mode=mode,
            risk_level=risk_level,
            status=status,
            idempotency_key=idempotency_key,
            details_json=details or {},
            executed_by=actor,
        )
        self.db.add(action)
        self.db.commit()
        self.db.refresh(action)
        return action
