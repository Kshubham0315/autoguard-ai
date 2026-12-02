from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.exceptions import AutoGuardError
from app.db.models import Incident, RootCauseHypothesis, User
from app.db.session import get_db
from app.schemas.incidents import IncidentOut, IncidentStatusUpdate
from app.services.audit import record_audit_event
from app.services.drift_detector import DriftDetectorService
from app.services.rca_engine import RCAEngine

router = APIRouter(prefix="/incidents", tags=["incidents"])


def _attach_hypotheses(db: Session, inc: Incident) -> IncidentOut:
    hyps = db.query(RootCauseHypothesis).filter(RootCauseHypothesis.incident_id == inc.id).all()
    out = IncidentOut.model_validate(inc)
    out.hypotheses = hyps
    return out


@router.get("", response_model=List[IncidentOut])
def list_incidents(
    model_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(Incident)
    if model_id:
        q = q.filter(Incident.model_id == model_id)
    if status:
        q = q.filter(Incident.status == status)
    items = q.order_by(Incident.created_at.desc()).limit(limit).all()
    return [_attach_hypotheses(db, inc) for inc in items]


@router.post("/{model_id}/investigate", response_model=IncidentOut)
def trigger_investigation(
    model_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    drift_ev = DriftDetectorService(db).analyze_drift(model_id=model_id, persist=True)
    inc = RCAEngine(db).investigate_and_create_incident(model_id=model_id, drift_event=drift_ev, trigger_type="manual_investigation")
    record_audit_event(db, actor=user.username, role=user.role, action="incident.investigate", resource_type="incident", resource_id=inc.id)
    return _attach_hypotheses(db, inc)


@router.patch("/{incident_id}/status", response_model=IncidentOut)
def update_incident_status(
    incident_id: str,
    payload: IncidentStatusUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    inc = db.query(Incident).filter(Incident.id == incident_id).first()
    if not inc:
        raise AutoGuardError(status_code=404, code="INCIDENT_NOT_FOUND", message="Incident not found")
    inc.status = payload.status
    if payload.status in {"resolved", "mitigated"}:
        inc.resolved_at = datetime.now(timezone.utc)
    tl = list(inc.timeline_json or [])
    tl.append({"timestamp": datetime.now(timezone.utc).isoformat(), "stage": "STATUS_UPDATE", "detail": f"Set to {payload.status}: {payload.note}"})
    inc.timeline_json = tl
    db.commit()
    db.refresh(inc)
    record_audit_event(db, actor=user.username, role=user.role, action="incident.status_update", resource_type="incident", resource_id=inc.id, details={"status": payload.status})
    return _attach_hypotheses(db, inc)
