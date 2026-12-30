"""Versioned response contracts published through OpenAPI."""

from typing import Literal

from pydantic import BaseModel, Field


class ImageQuality(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    issues: list[str]


class Candidate(BaseModel):
    code: str
    name: str
    score: float = Field(ge=0, le=1)


class ModelInfo(BaseModel):
    available: bool
    domain: Literal["dermoscopy"] | None
    clinical_validation: Literal[False]
    class_count: int = Field(ge=0)


class PhotoResult(BaseModel):
    """retake: unusable photo. checked: usable, no model output. matched: model output."""

    id: str
    status: Literal["retake", "checked", "matched"]
    reason: Literal["model_off", "out_of_scope", "model_failed"] | None
    quality: ImageQuality
    candidates: list[Candidate]
    needs_review: bool
    attention: list[list[float]] | None = Field(
        description="Class activation map for the first candidate, rows top to bottom, values 0-1."
    )
    model: ModelInfo
    elapsed_ms: int = Field(ge=0)
