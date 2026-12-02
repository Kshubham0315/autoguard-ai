from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentWorkflowRequest(BaseModel):
    model_id: str
    incident_id: Optional[str] = None
    auto_retrain: bool = True
    seed: int = 42


class AgentExecutionOut(BaseModel):
    id: str
    workflow_id: str
    incident_id: Optional[str] = None
    agent_name: str
    step_order: int
    status: str
    input_json: Dict[str, Any]
    output_json: Dict[str, Any]
    llm_used: bool
    duration_ms: float
    created_at: datetime

    model_config = {"from_attributes": True}


class AgentWorkflowResponse(BaseModel):
    workflow_id: str
    incident_id: str
    status: str
    llm_mode: str
    final_decision: str
    steps: List[AgentExecutionOut]
