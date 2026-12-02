from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.core.logging import request_id_ctx
from app.db.models import AuditEvent


def record_audit_event(
    db: Session,
    *,
    actor: str,
    role: str,
    action: str,
    resource_type: str,
    resource_id: str = "",
    status: str = "success",
    details: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    """Persist an immutable audit log entry."""
    event = AuditEvent(
        actor=actor,
        role=role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        status=status,
        details_json=details or {},
        request_id=request_id_ctx.get(),
    )
    db.add(event)
    db.commit()
    db.refresh(event)
    return event
