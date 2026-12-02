from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelRegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=128)
    description: str = ""
    task_type: str = Field(default="classification", pattern="^(classification|regression)$")
    algorithm: str = Field(default="random_forest", pattern="^(random_forest|xgboost|logistic_regression|gradient_boosting)$")
    feature_names: List[str] = Field(..., min_length=1)
    target_name: str = "target"
    operating_mode: str = Field(default="assisted", pattern="^(observe|assisted|autonomous)$")
    training_data: List[Dict[str, Any]] = Field(..., min_length=20)
    seed: int = 42


class ModelVersionOut(BaseModel):
    id: str
    model_id: str
    version: str
    algorithm: str
    artifact_sha256: str
    mlflow_run_id: Optional[str] = None
    status: str
    metrics: Dict[str, Any]
    training_metadata: Dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}


class RegisteredModelOut(BaseModel):
    id: str
    name: str
    description: str
    task_type: str
    feature_names: List[str]
    target_name: str
    operating_mode: str
    champion_version_id: Optional[str] = None
    baseline_stats: Dict[str, Any]
    created_at: datetime
    updated_at: datetime
    versions: List[ModelVersionOut] = []

    model_config = {"from_attributes": True}


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., min_length=1, max_length=1000)
    ground_truth: Optional[List[float]] = None
    version_id: Optional[str] = None


class PredictionItem(BaseModel):
    prediction: Optional[float]
    probabilities: Optional[List[float]] = None
    confidence: Optional[float] = None
    schema_valid: bool = True
    has_missing: bool = False
    error: Optional[str] = None


class PredictResponse(BaseModel):
    model_id: str
    version_id: str
    latency_ms: float
    predictions: List[PredictionItem]
