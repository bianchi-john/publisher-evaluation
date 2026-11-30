"""Stable application errors shared by the command line and the HTTP API."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HTTP_STATUS = {
    "INVALID_INPUT": 422,
    "INVALID_URL": 422,
    "NOT_FOUND": 404,
    "PAYLOAD_TOO_LARGE": 413,
    "NETWORK_REQUIRED": 409,
    "NETWORK_ERROR": 502,
    "EXTRACTION_FAILED": 422,
    "LENGTH_OUT_OF_RANGE": 422,
    "NOT_AN_ARTICLE": 422,
    "NON_ENGLISH": 422,
    "MODEL_NOT_RUNNABLE": 409,
    "MODEL_INVALID": 422,
    "TOO_MANY_REQUESTS": 429,
    "LOCAL_ONLY": 403,
    "INTERNAL_ERROR": 500,
}


@dataclass(slots=True)
class AppError(Exception):
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.code not in HTTP_STATUS:
            raise ValueError(f"unknown application error code: {self.code}")
        Exception.__init__(self, self.message)

    @property
    def status(self) -> int:
        return HTTP_STATUS[self.code]

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}
