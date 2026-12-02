from typing import List
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.models import RegisteredModel, User
from app.db.session import get_db
from app.schemas.models import ModelRegisterRequest, PredictRequest, PredictResponse, PredictionItem, RegisteredModelOut
from app.services.audit import record_audit_event
from app.services.model_registry import ModelRegistryService

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=List[RegisteredModelOut])
def list_models(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return db.query(RegisteredModel).order_by(RegisteredModel.created_at.desc()).all()


@router.get("/{model_id}", response_model=RegisteredModelOut)
def get_model(model_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    model = db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
    if not model:
        from app.core.exceptions import AutoGuardError
        raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")
    return model


@router.post("/register", response_model=RegisteredModelOut)
def register_model(
    payload: ModelRegisterRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    svc = ModelRegistryService(db)
    model = svc.register_and_train(
        name=payload.name,
        description=payload.description,
        task_type=payload.task_type,
        algorithm=payload.algorithm,
        feature_names=payload.feature_names,
        target_name=payload.target_name,
        operating_mode=payload.operating_mode,
        training_data=payload.training_data,
        seed=payload.seed,
    )
    record_audit_event(
        db,
        actor=user.username,
        role=user.role,
        action="model.register",
        resource_type="registered_model",
        resource_id=model.id,
        details={"name": model.name, "algorithm": payload.algorithm},
    )
    return model


@router.post("/{model_id}/predict", response_model=PredictResponse)
def predict(
    model_id: str,
    payload: PredictRequest,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    svc = ModelRegistryService(db)
    version, total_ms, items = svc.predict(
        model_id=model_id,
        records=payload.records,
        ground_truth=payload.ground_truth,
        version_id=payload.version_id,
    )
    return PredictResponse(
        model_id=model_id,
        version_id=version.id,
        latency_ms=total_ms,
        predictions=[PredictionItem(**i) for i in items],
    )
