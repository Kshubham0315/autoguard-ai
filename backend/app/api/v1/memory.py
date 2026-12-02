from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.models import ReliabilityMemory, User
from app.db.session import get_db
from app.schemas.memory import MemoryMatchOut, MemoryOut
from app.services.reliability_memory import ReliabilityMemoryService

router = APIRouter(prefix="/memory", tags=["reliability-memory"])


@router.get("", response_model=List[MemoryOut])
def list_memories(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return db.query(ReliabilityMemory).order_by(ReliabilityMemory.created_at.desc()).limit(limit).all()


@router.get("/search", response_model=List[MemoryMatchOut])
def search_memories(
    q: str = Query(..., min_length=2),
    features: Optional[str] = None,
    top_k: int = Query(default=3, ge=1, le=10),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    feat_list = [f.strip() for f in features.split(",") if f.strip()] if features else []
    matches = ReliabilityMemoryService(db).retrieve_similar(query_text=q, affected_features=feat_list, top_k=top_k)
    return [MemoryMatchOut(**m) for m in matches]
