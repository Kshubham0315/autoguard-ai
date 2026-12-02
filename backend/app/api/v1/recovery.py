from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.models import EvaluationReport, PromotionRequest, RecoveryAction, TrainingRun, User
from app.db.session import get_db
from app.schemas.models import ModelVersionOut
from app.schemas.recovery import (
    EvaluationReportOut,
    PromotionDecisionRequest,
    PromotionRequestOut,
    RecoveryActionOut,
    RetrainRequest,
    RollbackRequest,
    TrainingRunOut,
)
from app.services.audit import record_audit_event
from app.services.champion_challenger import ChampionChallengerService
from app.services.retraining import RetrainingService

router = APIRouter(prefix="/recovery", tags=["recovery"])


@router.post("/retrain", response_model=TrainingRunOut)
def trigger_retrain(
    payload: RetrainRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    run = RetrainingService(db).retrain_challenger(
        model_id=payload.model_id,
        algorithm=payload.algorithm,
        incident_id=payload.incident_id,
        use_recent_predictions=payload.use_recent_predictions,
        seed=payload.seed,
    )
    record_audit_event(db, actor=user.username, role=user.role, action="recovery.retrain", resource_type="training_run", resource_id=run.id)
    return run


@router.get("/training-runs", response_model=List[TrainingRunOut])
def list_training_runs(
    model_id: Optional[str] = None,
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(TrainingRun)
    if model_id:
        q = q.filter(TrainingRun.model_id == model_id)
    return q.order_by(TrainingRun.created_at.desc()).limit(limit).all()


@router.post("/evaluate/{model_id}/{challenger_version_id}", response_model=EvaluationReportOut)
def evaluate_challenger(
    model_id: str,
    challenger_version_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    report, _ = ChampionChallengerService(db).evaluate_challenger(model_id, challenger_version_id)
    record_audit_event(db, actor=user.username, role=user.role, action="recovery.evaluate", resource_type="evaluation_report", resource_id=report.id)
    return report


@router.get("/evaluations", response_model=List[EvaluationReportOut])
def list_evaluations(
    model_id: Optional[str] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(EvaluationReport)
    if model_id:
        q = q.filter(EvaluationReport.model_id == model_id)
    return q.order_by(EvaluationReport.created_at.desc()).limit(50).all()


@router.get("/promotions", response_model=List[PromotionRequestOut])
def list_promotions(
    model_id: Optional[str] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(PromotionRequest)
    if model_id:
        q = q.filter(PromotionRequest.model_id == model_id)
    return q.order_by(PromotionRequest.created_at.desc()).limit(50).all()


@router.post("/promotions/{promotion_id}/approve", response_model=PromotionRequestOut)
def approve_promotion(
    promotion_id: str,
    payload: PromotionDecisionRequest = PromotionDecisionRequest(),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    req = ChampionChallengerService(db).approve_promotion(promotion_id, reviewer=user.username, reason=payload.reason)
    record_audit_event(db, actor=user.username, role=user.role, action="recovery.promote_approved", resource_type="promotion_request", resource_id=req.id)
    return req


@router.post("/promotions/{promotion_id}/reject", response_model=PromotionRequestOut)
def reject_promotion(
    promotion_id: str,
    payload: PromotionDecisionRequest = PromotionDecisionRequest(),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    req = ChampionChallengerService(db).reject_promotion(promotion_id, reviewer=user.username, reason=payload.reason)
    record_audit_event(db, actor=user.username, role=user.role, action="recovery.promote_rejected", resource_type="promotion_request", resource_id=req.id)
    return req


@router.post("/rollback", response_model=ModelVersionOut)
def rollback_champion(
    payload: RollbackRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    version = ChampionChallengerService(db).rollback(
        model_id=payload.model_id,
        target_version_id=payload.target_version_id,
        actor=user.username,
        reason=payload.reason,
    )
    record_audit_event(db, actor=user.username, role=user.role, action="recovery.rollback", resource_type="model_version", resource_id=version.id, details={"reason": payload.reason})
    return version


@router.get("/actions", response_model=List[RecoveryActionOut])
def list_recovery_actions(
    model_id: Optional[str] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(RecoveryAction)
    if model_id:
        q = q.filter(RecoveryAction.model_id == model_id)
    return q.order_by(RecoveryAction.created_at.desc()).limit(50).all()
