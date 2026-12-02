from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_roles
from app.db.models import User
from app.db.session import get_db
from app.schemas.simulation import ChaosRunRequest, ChaosRunResponse
from app.services.audit import record_audit_event
from app.services.chaos_lab import ChaosLabService

router = APIRouter(prefix="/chaos", tags=["chaos-lab"])


@router.post("/run", response_model=ChaosRunResponse)
def run_chaos_experiment(
    payload: ChaosRunRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    result = ChaosLabService(db).run_chaos_scenario(
        model_id=payload.model_id,
        scenario_name=payload.scenario_name,
        seed=payload.seed,
    )
    record_audit_event(
        db,
        actor=user.username,
        role=user.role,
        action="chaos.run",
        resource_type="registered_model",
        resource_id=payload.model_id,
        details={"scenario": payload.scenario_name, "passed": result["passed"]},
    )
    return ChaosRunResponse(**result)
