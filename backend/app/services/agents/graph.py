import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.core.exceptions import AutoGuardError
from app.db.models import AgentExecution, DriftEvent, Incident, RegisteredModel, RootCauseHypothesis
from app.services.agents.state import ReliabilityState
from app.services.champion_challenger import ChampionChallengerService
from app.services.digital_twin import DigitalTwinService
from app.services.drift_detector import DriftDetectorService
from app.services.llm_client import LLMClient
from app.services.observability import ObservabilityService
from app.services.rca_engine import RCAEngine
from app.services.recovery_controller import RecoveryController
from app.services.reliability_memory import ReliabilityMemoryService
from app.services.retraining import RetrainingService


class ReliabilityAgentTeam:
    """7-agent LangGraph reliability workflow with checkpointing and deterministic fallback."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.obs = ObservabilityService(db)
        self.drift = DriftDetectorService(db)
        self.rca = RCAEngine(db)
        self.twin = DigitalTwinService(db)
        self.retrain = RetrainingService(db)
        self.cc = ChampionChallengerService(db)
        self.recovery = RecoveryController(db)
        self.memory = ReliabilityMemoryService(db)
        self.llm = LLMClient()

    def _record_step(
        self,
        state: ReliabilityState,
        agent_name: str,
        step_order: int,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        duration_ms: float,
        llm_used: bool = False,
    ) -> None:
        exec_row = AgentExecution(
            workflow_id=state["workflow_id"],
            incident_id=state.get("incident_id"),
            agent_name=agent_name,
            step_order=step_order,
            status="completed",
            input_json=input_data,
            output_json=output_data,
            llm_used=llm_used,
            duration_ms=round(duration_ms, 2),
        )
        self.db.add(exec_row)
        self.db.commit()
        self.db.refresh(exec_row)
        steps = list(state.get("steps", []))
        steps.append({
            "id": exec_row.id,
            "workflow_id": exec_row.workflow_id,
            "incident_id": exec_row.incident_id,
            "agent_name": agent_name,
            "step_order": step_order,
            "status": "completed",
            "input_json": input_data,
            "output_json": output_data,
            "llm_used": llm_used,
            "duration_ms": exec_row.duration_ms,
            "created_at": exec_row.created_at,
        })
        state["steps"] = steps

    def _sentinel_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        model_id = state["model_id"]
        window = self.obs.compute_window(model_id, persist=True)
        drift_ev = self.drift.analyze_drift(model_id, persist=True)

        incident_id = state.get("incident_id")
        if not incident_id:
            inc = self.rca.investigate_and_create_incident(model_id, drift_ev, trigger_type="sentinel_agent")
            incident_id = inc.id
        else:
            inc = self.db.query(Incident).filter(Incident.id == incident_id).first()

        out = {
            "reliability_score": window.reliability_score,
            "drift_score": drift_ev.score,
            "drift_severity": drift_ev.severity,
            "incident_id": incident_id,
        }
        state["incident_id"] = incident_id
        state["drift_event_id"] = drift_ev.id
        state["drift_severity"] = drift_ev.severity
        state["drift_score"] = drift_ev.score
        state["suspicious_features"] = inc.suspicious_features if inc else []
        self._record_step(state, "Sentinel Agent", 1, {"model_id": model_id}, out, (time.perf_counter() - t0) * 1000)
        return state

    def _detective_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        inc = self.db.query(Incident).filter(Incident.id == state["incident_id"]).first()
        feats = inc.suspicious_features if inc else []
        matches = self.memory.retrieve_similar(
            query_text=inc.summary if inc else state.get("drift_severity", ""),
            affected_features=feats,
            top_k=2,
        )
        serialized_matches = [
            {
                "memory_id": m["memory"].id,
                "similarity": m["similarity_score"],
                "strategy": m["memory"].recovery_strategy,
            }
            for m in matches
        ]
        state["memory_matches"] = serialized_matches
        out = {"suspicious_features": feats, "historical_matches": serialized_matches}
        self._record_step(state, "Detective Agent", 2, {"incident_id": state["incident_id"]}, out, (time.perf_counter() - t0) * 1000)
        return state

    def _rca_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        hyps = self.db.query(RootCauseHypothesis).filter(RootCauseHypothesis.incident_id == state["incident_id"]).all()
        state["hypotheses_count"] = len(hyps)
        out = {
            "hypotheses_generated": len(hyps),
            "top_hypothesis": hyps[0].hypothesis if hyps else "None",
            "top_confidence": hyps[0].confidence if hyps else 0.0,
        }
        self._record_step(state, "RCA Agent", 3, {"suspicious_features": state.get("suspicious_features", [])}, out, (time.perf_counter() - t0) * 1000)
        return state

    def _simulation_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        exp = self.twin.run_simulation(
            model_id=state["model_id"],
            name=f"Agent-Sim-{state['workflow_id'][:8]}",
            scenario_type="feature_shift",
            magnitude=0.25,
            target_features=state.get("suspicious_features") or None,
            sample_size=120,
            seed=state.get("seed", 42),
        )
        state["simulation_id"] = exp.id
        out = {
            "simulation_id": exp.id,
            "impact_summary": exp.impact_summary,
            "recommended_strategy": exp.recovery_comparison[-1]["strategy"] if exp.recovery_comparison else "no_action",
        }
        self._record_step(state, "Simulation Agent", 4, {"scenario": "feature_shift"}, out, (time.perf_counter() - t0) * 1000)
        return state

    def _recovery_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        if not state.get("auto_retrain", True):
            out = {"action": "skipped_retraining", "reason": "auto_retrain=False"}
            self._record_step(state, "Recovery Agent", 5, {"auto_retrain": False}, out, (time.perf_counter() - t0) * 1000)
            return state

        policy_act = self.recovery.execute_policy_action(
            model_id=state["model_id"],
            action_type="trigger_retraining",
            idempotency_key=f"wf-{state['workflow_id']}-retrain",
            incident_id=state.get("incident_id"),
            details={"drift_score": state.get("drift_score")},
            actor="Recovery Agent",
        )
        if policy_act.status != "executed":
            out = {"action": "trigger_retraining", "policy_status": policy_act.status}
            self._record_step(state, "Recovery Agent", 5, {"mode": policy_act.mode}, out, (time.perf_counter() - t0) * 1000)
            return state

        run = self.retrain.retrain_challenger(
            model_id=state["model_id"],
            algorithm="xgboost",
            incident_id=state.get("incident_id"),
            seed=state.get("seed", 42),
        )
        state["training_run_id"] = run.id
        state["challenger_version_id"] = run.challenger_version_id
        out = {"training_run_id": run.id, "status": run.status, "challenger_version_id": run.challenger_version_id, "metrics": run.metrics}
        self._record_step(state, "Recovery Agent", 5, {"algorithm": "xgboost"}, out, (time.perf_counter() - t0) * 1000)
        return state

    def _auditor_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        challenger_id = state.get("challenger_version_id")
        if not challenger_id:
            state["gates_passed"] = False
            state["final_decision"] = "monitoring_only_no_challenger"
            out = {"decision": state["final_decision"]}
            self._record_step(state, "Auditor Agent", 6, {}, out, (time.perf_counter() - t0) * 1000)
            return state

        report, promo = self.cc.evaluate_challenger(state["model_id"], challenger_id)
        state["evaluation_report_id"] = report.id
        state["promotion_request_id"] = promo.id
        state["gates_passed"] = report.gates_passed

        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == state["model_id"]).first()
        if report.gates_passed and model and model.operating_mode == "autonomous" and not self.recovery.is_emergency_stop_active():
            self.cc.approve_promotion(promo.id, reviewer="Auditor Agent (Autonomous)", reason="All promotion gates passed in autonomous mode")
            state["final_decision"] = "challenger_promoted_autonomously"
        elif report.gates_passed:
            state["final_decision"] = "promotion_pending_human_approval"
        else:
            state["final_decision"] = "promotion_rejected_gates_failed"

        out = {"gates_passed": report.gates_passed, "decision": state["final_decision"], "gate_details": report.gate_details}
        self._record_step(state, "Auditor Agent", 6, {"challenger_version_id": challenger_id}, out, (time.perf_counter() - t0) * 1000)
        return state

    def _reporting_node(self, state: ReliabilityState) -> ReliabilityState:
        t0 = time.perf_counter()
        fallback = (
            f"AutoGuard Reliability Workflow {state['workflow_id'][:8]} completed. "
            f"Drift severity={state.get('drift_severity')}, max PSI={state.get('drift_score', 0.0):.3f}. "
            f"Suspicious features: {', '.join(state.get('suspicious_features', [])) or 'none'}. "
            f"Final decision: {state.get('final_decision')}."
        )
        llm_res = self.llm.summarize(
            f"Summarize this ML reliability incident and decision in 3 concise sentences:\n{fallback}",
            fallback_text=fallback,
        )
        state["report_summary"] = llm_res["text"]
        state["llm_mode"] = llm_res["provider"]

        inc = self.db.query(Incident).filter(Incident.id == state["incident_id"]).first()
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == state["model_id"]).first()
        if inc:
            tl = list(inc.timeline_json or [])
            tl.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": "VALIDATE_AND_REPORT",
                "detail": f"Decision={state.get('final_decision')} ({llm_res['provider']})",
            })
            inc.timeline_json = tl
            if state.get("final_decision") == "challenger_promoted_autonomously":
                inc.status = "mitigated"
            self.db.commit()

            if model:
                self.memory.store_from_incident(
                    incident=inc,
                    model_name=model.name,
                    root_cause_summary=inc.summary,
                    recovery_strategy=state.get("final_decision", "investigated"),
                    outcome=inc.status,
                )

        out = {"report_summary": state["report_summary"], "llm_mode": state["llm_mode"]}
        self._record_step(state, "Reporting Agent", 7, {"incident_id": state["incident_id"]}, out, (time.perf_counter() - t0) * 1000, llm_used=llm_res["llm_used"])
        return state

    def run_workflow(self, model_id: str, incident_id: Optional[str] = None, auto_retrain: bool = True, seed: int = 42) -> ReliabilityState:
        model = self.db.query(RegisteredModel).filter(RegisteredModel.id == model_id).first()
        if not model:
            raise AutoGuardError(status_code=404, code="MODEL_NOT_FOUND", message="Model not found")

        builder = StateGraph(ReliabilityState)
        builder.add_node("sentinel", self._sentinel_node)
        builder.add_node("detective", self._detective_node)
        builder.add_node("rca", self._rca_node)
        builder.add_node("simulation", self._simulation_node)
        builder.add_node("recovery", self._recovery_node)
        builder.add_node("auditor", self._auditor_node)
        builder.add_node("reporting", self._reporting_node)

        builder.add_edge(START, "sentinel")
        builder.add_edge("sentinel", "detective")
        builder.add_edge("detective", "rca")
        builder.add_edge("rca", "simulation")
        builder.add_edge("simulation", "recovery")
        builder.add_edge("recovery", "auditor")
        builder.add_edge("auditor", "reporting")
        builder.add_edge("reporting", END)

        graph = builder.compile(checkpointer=MemorySaver())
        wf_id = str(uuid.uuid4())
        init_state: ReliabilityState = {
            "workflow_id": wf_id,
            "model_id": model_id,
            "incident_id": incident_id,
            "auto_retrain": auto_retrain,
            "seed": seed,
            "steps": [],
        }
        final_state = graph.invoke(init_state, config={"configurable": {"thread_id": wf_id}})
        return final_state
