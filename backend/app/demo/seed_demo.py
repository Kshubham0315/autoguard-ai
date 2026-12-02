"""
Reproducible End-to-End Demo & Database Seeder for AutoGuard AI.
Uses the Breast Cancer Wisconsin dataset from scikit-learn.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.init_db import init_db
from app.db.models import RegisteredModel
from app.db.session import SessionLocal
from app.services.agents.graph import ReliabilityAgentTeam
from app.services.chaos_lab import ChaosLabService
from app.services.digital_twin import DigitalTwinService
from app.services.drift_detector import DriftDetectorService
from app.services.model_registry import ModelRegistryService
from app.services.observability import ObservabilityService

logger = get_logger(__name__)


def seed_demo_data(db: Session) -> str:
    init_db(db)
    existing = db.query(RegisteredModel).filter(RegisteredModel.name == "breast-cancer-sentinel").first()
    if existing:
        logger.info("Demo model 'breast-cancer-sentinel' already exists.")
        return existing.id

    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    # Clean feature names for JSON/API friendliness
    clean_cols = [c.replace(" ", "_") for c in data.feature_names]
    rename_map = dict(zip(data.feature_names, clean_cols))
    df = df.rename(columns=rename_map)

    train_df = df.iloc[:380].reset_index(drop=True)
    prod_base_df = df.iloc[380:460].reset_index(drop=True)
    prod_drift_df = df.iloc[460:530].reset_index(drop=True).copy()

    registry = ModelRegistryService(db)
    model = registry.register_and_train(
        name="breast-cancer-sentinel",
        description="Breast Cancer Wisconsin diagnostic classifier monitored by AutoGuard AI.",
        task_type="classification",
        algorithm="random_forest",
        feature_names=clean_cols,
        target_name="target",
        operating_mode="assisted",
        training_data=train_df.to_dict(orient="records"),
        seed=42,
    )

    obs = ObservabilityService(db)
    drift = DriftDetectorService(db)

    # Baseline predictions
    registry.predict(
        model_id=model.id,
        records=prod_base_df[clean_cols].to_dict(orient="records"),
        ground_truth=prod_base_df["target"].astype(float).tolist(),
    )
    obs.compute_window(model.id, persist=True)
    drift.analyze_drift(model.id, persist=True)

    # Controlled drift injection on top 4 features
    rng = np.random.default_rng(42)
    for col in clean_cols[:4]:
        std = float(train_df[col].std()) or 1.0
        prod_drift_df[col] = prod_drift_df[col].astype(float) + 2.5 * std
    mask = rng.random(len(prod_drift_df)) < 0.20
    prod_drift_df.loc[mask, clean_cols[0]] = None

    registry.predict(
        model_id=model.id,
        records=prod_drift_df[clean_cols].to_dict(orient="records"),
        ground_truth=prod_drift_df["target"].astype(float).tolist(),
    )

    # Run full 7-agent LangGraph workflow (Sentinel -> Detective -> RCA -> Simulation -> Recovery -> Auditor -> Reporting)
    team = ReliabilityAgentTeam(db)
    team.run_workflow(model_id=model.id, auto_retrain=True, seed=42)

    # Also run a Digital Twin scenario and Chaos Lab check
    DigitalTwinService(db).run_simulation(
        model_id=model.id,
        name="Baseline vs 30% Covariate Shift",
        scenario_type="feature_shift",
        magnitude=0.30,
        target_features=clean_cols[:4],
        seed=42,
    )
    ChaosLabService(db).run_chaos_scenario(model_id=model.id, scenario_name="data_drift_attack", seed=42)

    logger.info(f"Seeded end-to-end demo for model '{model.name}' ({model.id}).")
    return model.id


if __name__ == "__main__":
    session = SessionLocal()
    try:
        mid = seed_demo_data(session)
        print(f"Demo seeded successfully. Model ID: {mid}")
    finally:
        session.close()
