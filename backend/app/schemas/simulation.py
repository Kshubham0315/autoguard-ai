from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SimulationRequest(BaseModel):
    model_id: str
    name: str = "What-If Experiment"
    scenario_type: str = Field(
        ...,
        pattern="^(feature_shift|missing_values|outliers|latency_spike|class_imbalance|schema_breakage|noisy_inputs|concept_drift)$",
    )
    magnitude: float = Field(default=0.2, ge=0.05, le=2.0)
    target_features: Optional[List[str]] = None
    sample_size: int = Field(default=200, ge=30, le=2000)
    seed: int = 42


class SimulationOut(BaseModel):
    id: str
    model_id: str
    name: str
    scenario_type: str
    seed: int
    config_json: Dict[str, Any]
    baseline_metrics: Dict[str, Any]
    simulated_metrics: Dict[str, Any]
    recovery_comparison: List[Dict[str, Any]]
    impact_summary: str
    created_at: datetime

    model_config = {"from_attributes": True}


class ChaosRunRequest(BaseModel):
    model_id: str
    scenario_name: str = Field(
        ...,
        pattern="^(data_drift_attack|missing_value_explosion|feature_corruption|prediction_collapse|latency_spike|concept_drift|schema_breakage|class_imbalance)$",
    )
    seed: int = 42


class ChaosRunResponse(BaseModel):
    model_id: str
    scenario_name: str
    detected: bool
    drift_score: float
    severity: str
    incident_created: bool
    incident_id: Optional[str] = None
    detection_latency_ms: float
    recommended_recovery: str
    passed: bool
    report_summary: str
