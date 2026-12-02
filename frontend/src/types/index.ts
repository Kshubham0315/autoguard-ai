export interface ModelVersion {
  id: string;
  model_id: string;
  version: string;
  algorithm: string;
  artifact_sha256: string;
  mlflow_run_id?: string;
  status: 'champion' | 'challenger' | 'archived' | 'rejected';
  metrics: Record<string, number | null>;
  training_metadata: Record<string, unknown>;
  created_at: string;
}

export interface RegisteredModel {
  id: string;
  name: string;
  description: string;
  task_type: string;
  feature_names: string[];
  target_name: string;
  operating_mode: 'observe' | 'assisted' | 'autonomous';
  champion_version_id?: string;
  baseline_stats: Record<string, Record<string, number>>;
  created_at: string;
  updated_at: string;
  versions: ModelVersion[];
}

export interface MonitoringWindow {
  id: string;
  model_id: string;
  prediction_count: number;
  throughput_rps: number;
  error_rate: number;
  missing_rate: number;
  schema_error_rate: number;
  latency_p50: number;
  latency_p95: number;
  latency_p99: number;
  avg_confidence: number;
  accuracy?: number;
  reliability_score: number;
  score_breakdown: {
    overall: number;
    components: Record<string, number>;
    critical_cap_applied: boolean;
  };
  created_at: string;
}

export interface DriftEvent {
  id: string;
  model_id: string;
  drift_type: string;
  detector_name: string;
  severity: 'none' | 'low' | 'medium' | 'high' | 'critical';
  score: number;
  p_value?: number;
  is_statistically_significant: boolean;
  is_practically_significant: boolean;
  feature_drifts: Record<string, any>;
  summary: string;
  created_at: string;
}

export interface EarlyWarning {
  model_id: string;
  risk_score: number;
  risk_level: string;
  confidence: number;
  warning_indicators: string[];
  risk_factors: Array<{ factor: string; value: number; contribution: number }>;
  suggested_action: string;
  disclaimer: string;
}

export interface Hypothesis {
  id: string;
  incident_id: string;
  hypothesis: string;
  evidence_json: Record<string, unknown>;
  confidence: number;
  uncertainty_note: string;
  recommended_action: string;
}

export interface Incident {
  id: string;
  model_id: string;
  version_id?: string;
  title: string;
  severity: string;
  status: string;
  trigger_type: string;
  summary: string;
  suspicious_features: string[];
  evidence_json: Record<string, any>;
  timeline_json: Array<{ timestamp: string; stage: string; detail: string }>;
  report_markdown: string;
  created_at: string;
  hypotheses: Hypothesis[];
}

export interface AgentExecution {
  id: string;
  workflow_id: string;
  incident_id?: string;
  agent_name: string;
  step_order: number;
  status: string;
  input_json: Record<string, unknown>;
  output_json: Record<string, unknown>;
  llm_used: boolean;
  duration_ms: number;
  created_at: string;
}

export interface SimulationExperiment {
  id: string;
  model_id: string;
  name: string;
  scenario_type: string;
  seed: number;
  config_json: Record<string, unknown>;
  baseline_metrics: Record<string, number | null>;
  simulated_metrics: Record<string, number | null>;
  recovery_comparison: Array<Record<string, any>>;
  impact_summary: string;
  created_at: string;
}

export interface TrainingRun {
  id: string;
  model_id: string;
  algorithm: string;
  status: string;
  mlflow_run_id?: string;
  dataset_rows: number;
  metrics: Record<string, number | null>;
  challenger_version_id?: string;
  created_at: string;
}

export interface PromotionRequest {
  id: string;
  model_id: string;
  challenger_version_id: string;
  champion_version_id?: string;
  status: string;
  gates_passed: boolean;
  requested_by: string;
  reviewed_by?: string;
  reason: string;
  created_at: string;
}

export interface MemoryItem {
  id: string;
  model_name: string;
  problem_signature: string;
  affected_features: string[];
  root_cause_summary: string;
  recovery_strategy: string;
  outcome: string;
  effectiveness_score: number;
  created_at: string;
}

export interface AuditEvent {
  id: string;
  actor: string;
  role: string;
  action: string;
  resource_type: string;
  resource_id: string;
  status: string;
  details_json: Record<string, unknown>;
  request_id: string;
  created_at: string;
}
