from typing import Any, Dict
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.models import SystemSetting, User
from app.db.session import get_db
from app.services.audit import record_audit_event

router = APIRouter(prefix="/settings", tags=["settings"])


class SettingUpdate(BaseModel):
    value_json: Dict[str, Any]


@router.get("")
def get_all_settings(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rows = db.query(SystemSetting).all()
    return {r.key: r.value_json for r in rows}


@router.put("/{key}")
def update_setting(
    key: str,
    payload: SettingUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(["admin"])),
):
    row = db.query(SystemSetting).filter(SystemSetting.key == key).first()
    if row:
        row.value_json = payload.value_json
        row.updated_by = user.username
    else:
        row = SystemSetting(key=key, value_json=payload.value_json, updated_by=user.username)
        db.add(row)
    db.commit()
    record_audit_event(db, actor=user.username, role=user.role, action="settings.update", resource_type="system_setting", resource_id=key, details=payload.value_json)
    return {row.key: row.value_json}
