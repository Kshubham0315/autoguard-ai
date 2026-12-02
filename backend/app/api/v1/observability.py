from typing import List
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.models import DriftEvent, MonitoringWindow, User
from app.db.session import get_db
from app.schemas.observability import DriftCheckRequest, DriftEventOut, EarlyWarningOut, MonitoringWindowOut
from app.services.drift_detector import DriftDetectorService
from app.services.early_warning import EarlyWarningService
from app.services.observability import ObservabilityService

router = APIRouter(prefix="/observability", tags=["observability"])


@router.post("/{model_id}/window", response_model=MonitoringWindowOut)
def compute_monitoring_window(
    model_id: str,
    limit: int = Query(default=200, ge=10, le=2000),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return ObservabilityService(db).compute_window(model_id=model_id, limit=limit, persist=True)


@router.get("/{model_id}/windows", response_model=List[MonitoringWindowOut])
def list_monitoring_windows(
    model_id: str,
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return (
        db.query(MonitoringWindow)
        .filter(MonitoringWindow.model_id == model_id)
        .order_by(MonitoringWindow.created_at.desc())
        .limit(limit)
        .all()
    )


@router.post("/{model_id}/drift-check", response_model=DriftEventOut)
def run_drift_check(
    model_id: str,
    payload: DriftCheckRequest = DriftCheckRequest(),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return DriftDetectorService(db).analyze_drift(model_id=model_id, window_size=payload.window_size, persist=True)


@router.get("/{model_id}/drifts", response_model=List[DriftEventOut])
def list_drift_events(
    model_id: str,
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return (
        db.query(DriftEvent)
        .filter(DriftEvent.model_id == model_id)
        .order_by(DriftEvent.created_at.desc())
        .limit(limit)
        .all()
    )


@router.get("/{model_id}/early-warning", response_model=EarlyWarningOut)
def get_early_warning(
    model_id: str,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return EarlyWarningService(db).predict_risk(model_id=model_id)
