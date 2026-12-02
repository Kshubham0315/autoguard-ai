import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from app.db.models import ModelVersion, RegisteredModel, SystemSetting
from app.services.champion_challenger import ChampionChallengerService
from app.services.recovery_controller import RecoveryController


def _get_token(client, username: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return resp.json()["access_token"]


def _make_bc_dataset(n_rows: int = 120):
    data = load_breast_cancer(as_frame=True)
    df = data.frame.iloc[:n_rows].copy()
    cols = [c.replace(" ", "_") for c in data.feature_names[:8]]
    rename = dict(zip(data.feature_names[:8], cols))
    df = df.rename(columns=rename)
    return df[cols + ["target"]], cols


def test_health_and_readiness(client):
    r1 = client.get("/api/v1/health")
    assert r1.status_code == 200
    assert r1.json()["status"] == "healthy"
    r2 = client.get("/api/v1/ready")
    assert r2.status_code == 200
    assert r2.json()["database"] == "connected"


def test_rbac_blocks_viewer_from_mutations(client):
    viewer_tok = _get_token(client, "viewer", "autoguard-viewer")
    df, cols = _make_bc_dataset(40)
    resp = client.post(
        "/api/v1/models/register",
        headers={"Authorization": f"Bearer {viewer_tok}"},
        json={
            "name": "blocked-model",
            "feature_names": cols,
            "training_data": df.to_dict(orient="records"),
        },
    )
    assert resp.status_code == 403


def test_end_to_end_lifecycle_drift_agents_retrain_rollback(client, db_session):
    admin_tok = _get_token(client, "admin", "autoguard-admin")
    headers = {"Authorization": f"Bearer {admin_tok}"}
    df, cols = _make_bc_dataset(150)

    # 1. Register model
    reg_resp = client.post(
        "/api/v1/models/register",
        headers=headers,
        json={
            "name": "bc-test-model",
            "description": "Test Breast Cancer model",
            "task_type": "classification",
            "algorithm": "random_forest",
            "feature_names": cols,
            "target_name": "target",
            "operating_mode": "assisted",
            "training_data": df.iloc[:100].to_dict(orient="records"),
            "seed": 42,
        },
    )
    assert reg_resp.status_code == 200
    model_data = reg_resp.json()
    model_id = model_data["id"]
    orig_champ_id = model_data["champion_version_id"]
    assert orig_champ_id is not None

    # 2. Valid predictions + schema-invalid prediction safely handled
    valid_recs = df.iloc[100:130][cols].to_dict(orient="records")
    gt = df.iloc[100:130]["target"].astype(float).tolist()
    pred_resp = client.post(
        f"/api/v1/models/{model_id}/predict",
        headers=headers,
        json={"records": valid_recs, "ground_truth": gt},
    )
    assert pred_resp.status_code == 200
    assert len(pred_resp.json()["predictions"]) == 30

    bad_rec = {k: v for k, v in valid_recs[0].items() if k != cols[0]}
    bad_resp = client.post(
        f"/api/v1/models/{model_id}/predict",
        headers=headers,
        json={"records": [bad_rec]},
    )
    assert bad_resp.status_code == 200
    assert bad_resp.json()["predictions"][0]["schema_valid"] is False

    # 3. Stable drift check -> no false high/critical incident
    drift_stable = client.post(f"/api/v1/observability/{model_id}/drift-check", headers=headers, json={"window_size": 30})
    assert drift_stable.status_code == 200
    assert drift_stable.json()["severity"] in {"none", "low"}

    # 4. Inject severe covariate shift
    drifted_df = df.iloc[100:140][cols].copy()
    for c in cols[:3]:
        drifted_df[c] = drifted_df[c].astype(float) + 3.0 * (float(df[c].std()) or 1.0)
    client.post(
        f"/api/v1/models/{model_id}/predict",
        headers=headers,
        json={"records": drifted_df.to_dict(orient="records"), "ground_truth": df.iloc[100:140]["target"].astype(float).tolist()},
    )
    drift_bad = client.post(f"/api/v1/observability/{model_id}/drift-check", headers=headers, json={"window_size": 40})
    assert drift_bad.status_code == 200
    assert drift_bad.json()["severity"] in {"medium", "high", "critical"}
    assert drift_bad.json()["is_practically_significant"] is True

    # 5. Run 7-Agent LangGraph workflow (deterministic fallback)
    wf_resp = client.post(
        "/api/v1/agents/run",
        headers=headers,
        json={"model_id": model_id, "auto_retrain": True, "seed": 42},
    )
    assert wf_resp.status_code == 200
    wf = wf_resp.json()
    assert len(wf["steps"]) == 7
    assert wf["llm_mode"] in {"deterministic", "deterministic_fallback"}

    # 6. Digital Twin simulation does not mutate champion
    sim_resp = client.post(
        "/api/v1/digital-twin/simulate",
        headers=headers,
        json={"model_id": model_id, "name": "Test Shift", "scenario_type": "feature_shift", "magnitude": 0.3, "seed": 42},
    )
    assert sim_resp.status_code == 200
    assert sim_resp.json()["simulated_metrics"]["drift_psi"] >= 0.0
    m_after_sim = client.get(f"/api/v1/models/{model_id}", headers=headers).json()
    assert m_after_sim["champion_version_id"] == orig_champ_id

    # 7. Chaos Lab
    chaos_resp = client.post(
        "/api/v1/chaos/run",
        headers=headers,
        json={"model_id": model_id, "scenario_name": "data_drift_attack", "seed": 42},
    )
    assert chaos_resp.status_code == 200
    assert chaos_resp.json()["detected"] is True

    # 8. Promotion approval & Rollback
    promos = client.get(f"/api/v1/recovery/promotions?model_id={model_id}", headers=headers).json()
    pending = [p for p in promos if p["status"] == "pending"]
    if pending:
        p_id = pending[0]["id"]
        app_resp = client.post(f"/api/v1/recovery/promotions/{p_id}/approve", headers=headers, json={"reason": "Looks good"})
        assert app_resp.status_code == 200
        assert app_resp.json()["status"] == "approved"

        rb_resp = client.post(f"/api/v1/recovery/rollback", headers=headers, json={"model_id": model_id, "reason": "Test rollback"})
        assert rb_resp.status_code == 200
        assert rb_resp.json()["id"] == orig_champ_id

    # 9. Early Warning & Reliability Memory
    ew = client.get(f"/api/v1/observability/{model_id}/early-warning", headers=headers)
    assert ew.status_code == 200
    assert 0.0 <= ew.json()["risk_score"] <= 1.0

    mem_search = client.get("/api/v1/memory/search?q=covariate+shift", headers=headers)
    assert mem_search.status_code == 200


def test_challenger_below_threshold_rejected_and_emergency_stop(db_session):
    model = db_session.query(RegisteredModel).filter(RegisteredModel.name == "bc-test-model").first()
    assert model is not None

    # Create a low-accuracy challenger directly to test rejection gate
    bad_challenger = ModelVersion(
        model_id=model.id,
        version="v9.9.9-bad",
        algorithm="logistic_regression",
        artifact_path="invalid",
        artifact_sha256="0" * 64,
        status="challenger",
        metrics={"accuracy": 0.45, "f1": 0.40, "latency_ms_per_sample": 5.0},
    )
    db_session.add(bad_challenger)
    db_session.commit()
    db_session.refresh(bad_challenger)

    cc = ChampionChallengerService(db_session)
    report, promo = cc.evaluate_challenger(model.id, bad_challenger.id)
    assert report.gates_passed is False
    assert promo.status == "rejected"

    # Idempotency & Emergency Stop test
    rc = RecoveryController(db_session)
    a1 = rc.execute_policy_action(model_id=model.id, action_type="increase_monitoring", idempotency_key="idem-test-1")
    a2 = rc.execute_policy_action(model_id=model.id, action_type="increase_monitoring", idempotency_key="idem-test-1")
    assert a1.id == a2.id

    es = db_session.query(SystemSetting).filter(SystemSetting.key == "emergency_stop").first()
    es.value_json = {"active": True}
    db_session.commit()
    blocked = rc.execute_policy_action(model_id=model.id, action_type="trigger_retraining", idempotency_key="idem-test-2")
    assert blocked.status == "blocked_emergency_stop"
    es.value_json = {"active": False}
    db_session.commit()
