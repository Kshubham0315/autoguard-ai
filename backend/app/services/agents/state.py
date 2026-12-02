from typing import Any, Dict, List, Optional, TypedDict


class ReliabilityState(TypedDict, total=False):
    workflow_id: str
    model_id: str
    incident_id: Optional[str]
    auto_retrain: bool
    seed: int
    drift_event_id: Optional[str]
    drift_severity: str
    drift_score: float
    suspicious_features: List[str]
    memory_matches: List[Dict[str, Any]]
    hypotheses_count: int
    simulation_id: Optional[str]
    training_run_id: Optional[str]
    challenger_version_id: Optional[str]
    evaluation_report_id: Optional[str]
    promotion_request_id: Optional[str]
    gates_passed: bool
    final_decision: str
    report_summary: str
    llm_mode: str
    steps: List[Dict[str, Any]]
