from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.models import AgentExecution, User
from app.db.session import get_db
from app.schemas.agents import AgentExecutionOut, AgentWorkflowRequest, AgentWorkflowResponse
from app.services.agents.graph import ReliabilityAgentTeam
from app.services.audit import record_audit_event

router = APIRouter(prefix="/agents", tags=["agents"])


@router.post("/run", response_model=AgentWorkflowResponse)
def run_agent_workflow(
    payload: AgentWorkflowRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin", "operator"])),
):
    team = ReliabilityAgentTeam(db)
    state = team.run_workflow(
        model_id=payload.model_id,
        incident_id=payload.incident_id,
        auto_retrain=payload.auto_retrain,
        seed=payload.seed,
    )
    record_audit_event(
        db,
        actor=user.username,
        role=user.role,
        action="agents.run_workflow",
        resource_type="workflow",
        resource_id=state["workflow_id"],
        details={"model_id": payload.model_id, "final_decision": state.get("final_decision")},
    )
    return AgentWorkflowResponse(
        workflow_id=state["workflow_id"],
        incident_id=state["incident_id"],
        status="completed",
        llm_mode=state.get("llm_mode", "deterministic"),
        final_decision=state.get("final_decision", "completed"),
        steps=[AgentExecutionOut(**s) for s in state.get("steps", [])],
    )


@router.get("/executions", response_model=List[AgentExecutionOut])
def list_agent_executions(
    workflow_id: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(AgentExecution)
    if workflow_id:
        q = q.filter(AgentExecution.workflow_id == workflow_id)
    return q.order_by(AgentExecution.created_at.desc()).limit(limit).all()
