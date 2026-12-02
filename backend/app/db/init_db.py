from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.base import Base
from app.db.models import SystemSetting, User
from app.db.session import engine


def init_db(db: Session) -> None:
    """Create tables if needed and seed default users and settings."""
    Base.metadata.create_all(bind=engine)
    settings = get_settings()

    default_users = [
        ("admin", "admin@autoguard.local", "autoguard-admin", "admin"),
        ("operator", "operator@autoguard.local", "autoguard-operator", "operator"),
        ("viewer", "viewer@autoguard.local", "autoguard-viewer", "viewer"),
    ]
    for username, email, password, role in default_users:
        existing = db.query(User).filter(User.username == username).first()
        if not existing:
            db.add(
                User(
                    username=username,
                    email=email,
                    hashed_password=hash_password(password),
                    role=role,
                    is_active=True,
                )
            )

    default_settings = {
        "operating_mode": {"mode": settings.DEFAULT_OPERATING_MODE},
        "emergency_stop": {"active": settings.EMERGENCY_STOP},
        "drift_thresholds": {
            "psi_threshold": settings.DRIFT_PSI_THRESHOLD,
            "ks_alpha": settings.DRIFT_KS_ALPHA,
            "jsd_threshold": settings.DRIFT_JSD_THRESHOLD,
        },
        "promotion_gates": {
            "min_accuracy": settings.MIN_PROMOTION_ACCURACY,
            "min_f1": settings.MIN_PROMOTION_F1,
            "max_latency_ms": settings.MAX_PROMOTION_LATENCY_MS,
            "require_non_regression": True,
        },
        "llm_config": {
            "provider": settings.LLM_PROVIDER,
            "model": settings.LLM_MODEL,
        },
    }
    for key, val in default_settings.items():
        if not db.query(SystemSetting).filter(SystemSetting.key == key).first():
            db.add(SystemSetting(key=key, value_json=val, updated_by="system"))

    db.commit()
