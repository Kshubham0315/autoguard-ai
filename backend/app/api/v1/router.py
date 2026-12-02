from fastapi import APIRouter
from app.api.v1 import (
    agents,
    audit,
    auth,
    chaos,
    digital_twin,
    health,
    incidents,
    memory,
    models,
    observability,
    recovery,
    settings,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(models.router)
api_router.include_router(observability.router)
api_router.include_router(incidents.router)
api_router.include_router(agents.router)
api_router.include_router(digital_twin.router)
api_router.include_router(chaos.router)
api_router.include_router(recovery.router)
api_router.include_router(memory.router)
api_router.include_router(audit.router)
api_router.include_router(settings.router)
