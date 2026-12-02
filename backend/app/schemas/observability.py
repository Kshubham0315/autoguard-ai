from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DriftCheckRequest(BaseModel):
    window_size: int = Field(default=200, ge=20, le=5000)


class DriftEventOut(BaseModel):
    id: str
    model_id: str
    drift_type: str
    detector_name: str
    severity: str
    score: float
    p_value: Optional[float] = None
    is_statistically_significant: bool
    is_practically_significant: bool
    feature_drifts: Dict[str, Any]
    summary: str
    created_at: datetime

    model_config = {"from_attributes": True}


class MonitoringWindowOut(BaseModel):
    id: str
    model_id: str
    window_start: datetime
    window_end: datetime
    prediction_count: int
    throughput_rps: float
    error_rate: float
    missing_rate: float
    schema_error_rate: float
    latency_p50: float
    latency_p95: float
    latency_p99: float
    avg_confidence: float
    accuracy: Optional[float] = None
    reliability_score: float
    score_breakdown: Dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}


class EarlyWarningOut(BaseModel):
    model_id: str
    risk_score: float
    risk_level: str
    confidence: float
    warning_indicators: List[str]
    risk_factors: List[Dict[str, Any]]
    suggested_action: str
    disclaimer: str
