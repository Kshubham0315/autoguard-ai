from datetime import datetime
from typing import Any, Dict
from pydantic import BaseModel


class AuditEventOut(BaseModel):
    id: str
    actor: str
    role: str
    action: str
    resource_type: str
    resource_id: str
    status: str
    details_json: Dict[str, Any]
    request_id: str
    created_at: datetime

    model_config = {"from_attributes": True}
