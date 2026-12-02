from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class HypothesisOut(BaseModel):
    id: str
    incident_id: str
    hypothesis: str
    evidence_json: Dict[str, Any]
    confidence: float
    uncertainty_note: str
    recommended_action: str
    created_at: datetime

    model_config = {"from_attributes": True}


class IncidentOut(BaseModel):
    id: str
    model_id: str
    version_id: Optional[str] = None
    title: str
    severity: str
    status: str
    trigger_type: str
    summary: str
    suspicious_features: List[str]
    evidence_json: Dict[str, Any]
    timeline_json: List[Dict[str, Any]]
    report_markdown: str
    created_at: datetime
    resolved_at: Optional[datetime] = None
    hypotheses: List[HypothesisOut] = []

    model_config = {"from_attributes": True}


class IncidentStatusUpdate(BaseModel):
    status: str
    note: str = ""
