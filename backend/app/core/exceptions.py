from typing import Any, Optional
from fastapi import HTTPException, status


class AutoGuardError(HTTPException):
    """Structured domain exception for AutoGuard AI."""

    def __init__(
        self,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        code: str = "AUTOGUARD_ERROR",
        message: str = "An error occurred",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(
            status_code=status_code,
            detail={
                "error": {
                    "code": code,
                    "message": message,
                    "details": details,
                }
            },
        )
