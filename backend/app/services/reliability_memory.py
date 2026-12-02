from typing import Any, Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session

from app.db.models import Incident, ReliabilityMemory


class ReliabilityMemoryService:
    """Historical incident knowledge base with TF-IDF + feature-overlap similarity retrieval."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def store_from_incident(
        self,
        incident: Incident,
        model_name: str,
        root_cause_summary: str,
        recovery_strategy: str,
        outcome: str = "resolved",
        resolution_time_sec: float = 0.0,
        effectiveness_score: float = 0.85,
    ) -> ReliabilityMemory:
        mem = ReliabilityMemory(
            incident_id=incident.id,
            model_name=model_name,
            problem_signature=f"{incident.trigger_type} {incident.severity} {incident.summary}",
            affected_features=incident.suspicious_features or [],
            root_cause_summary=root_cause_summary,
            recovery_strategy=recovery_strategy,
            outcome=outcome,
            resolution_time_sec=resolution_time_sec,
            effectiveness_score=effectiveness_score,
        )
        self.db.add(mem)
        self.db.commit()
        self.db.refresh(mem)
        return mem

    def retrieve_similar(
        self,
        query_text: str,
        affected_features: Optional[List[str]] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        memories = self.db.query(ReliabilityMemory).order_by(ReliabilityMemory.created_at.desc()).all()
        if not memories:
            return []

        docs = [
            f"{m.model_name} {m.problem_signature} {' '.join(m.affected_features or [])} {m.root_cause_summary}"
            for m in memories
        ]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([query_text] + docs)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

        q_feats = set(affected_features or [])
        results: List[Dict[str, Any]] = []
        for idx, mem in enumerate(memories):
            text_sim = float(sims[idx])
            m_feats = set(mem.affected_features or [])
            feat_overlap = len(q_feats & m_feats) / max(len(q_feats | m_feats), 1) if (q_feats or m_feats) else 0.0
            combined = round(0.7 * text_sim + 0.3 * feat_overlap, 4)
            results.append({
                "memory": mem,
                "similarity_score": combined,
                "relevance_explanation": (
                    f"Text similarity={text_sim:.2f}, feature overlap={feat_overlap:.2f}. "
                    f"Previous strategy: '{mem.recovery_strategy}' (outcome={mem.outcome})."
                ),
            })

        results.sort(key=lambda x: x["similarity_score"], reverse=True)
        return results[:top_k]
