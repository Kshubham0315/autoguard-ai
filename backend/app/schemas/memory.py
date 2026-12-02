from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel


class MemoryOut(BaseModel):
    id: str
    incident_id: Optional[str] = None
    model_name: str
    problem_signature: str
    affected_features: List[str]
    root_cause_summary: str
    recovery_strategy: str
    outcome: str
    resolution_time_sec: float
    effectiveness_score: float
    created_at: datetime

    model_config = {"from_attributes": True}


class MemoryMatchOut(BaseModel):
    memory: MemoryOut
    similarity_score: float
    relevance_explanation: str
