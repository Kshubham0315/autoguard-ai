from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RetrainRequest(BaseModel):
    model_id: str
    incident_id: Optional[str] = None
    algorithm: str = Field(default="xgboost", pattern="^(random_forest|xgboost|logistic_regression|gradient_boosting)$")
    use_recent_predictions: bool = True
    seed: int = 42


class TrainingRunOut(BaseModel):
    id: str
    model_id: str
    incident_id: Optional[str] = None
    algorithm: str
    status: str
    mlflow_run_id: Optional[str] = None
    dataset_rows: int
    split_config: Dict[str, Any]
    metrics: Dict[str, Any]
    challenger_version_id: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class EvaluationReportOut(BaseModel):
    id: str
    model_id: str
    champion_version_id: str
    challenger_version_id: str
    comparison_json: Dict[str, Any]
    gates_passed: bool
    gate_details: List[Dict[str, Any]]
    summary: str
    created_at: datetime

    model_config = {"from_attributes": True}


class PromotionRequestOut(BaseModel):
    id: str
    model_id: str
    challenger_version_id: str
    champion_version_id: Optional[str] = None
    status: str
    gates_passed: bool
    requested_by: str
    reviewed_by: Optional[str] = None
    reason: str
    created_at: datetime
    reviewed_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class PromotionDecisionRequest(BaseModel):
    reason: str = ""


class RollbackRequest(BaseModel):
    model_id: str
    target_version_id: Optional[str] = None
    reason: str = "Manual rollback to previous stable champion"


class RecoveryActionOut(BaseModel):
    id: str
    model_id: str
    incident_id: Optional[str] = None
    action_type: str
    mode: str
    risk_level: str
    status: str
    idempotency_key: str
    details_json: Dict[str, Any]
    executed_by: str
    created_at: datetime

    model_config = {"from_attributes": True}
