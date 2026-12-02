from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.models import SimulationExperiment, User
from app.db.session import get_db
from app.schemas.simulation import SimulationOut, SimulationRequest
from app.services.audit import record_audit_event
from app.services.digital_twin import DigitalTwinService

router = APIRouter(prefix="/digital-twin", tags=["digital-twin"])


@router.post("/simulate", response_model=SimulationOut)
def run_simulation(
    payload: SimulationRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    exp = DigitalTwinService(db).run_simulation(
        model_id=payload.model_id,
        name=payload.name,
        scenario_type=payload.scenario_type,
        magnitude=payload.magnitude,
        target_features=payload.target_features,
        sample_size=payload.sample_size,
        seed=payload.seed,
    )
    record_audit_event(db, actor=user.username, role=user.role, action="digital_twin.simulate", resource_type="simulation", resource_id=exp.id)
    return exp


@router.get("/experiments", response_model=List[SimulationOut])
def list_simulations(
    model_id: Optional[str] = None,
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(SimulationExperiment)
    if model_id:
        q = q.filter(SimulationExperiment.model_id == model_id)
    return q.order_by(SimulationExperiment.created_at.desc()).limit(limit).all()
