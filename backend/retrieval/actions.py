"""Structured Action Card & Recall Response Pydantic schemas."""

from __future__ import annotations

from typing import Any, Literal, Union

from pydantic import BaseModel, Field


class RecipeCard(BaseModel):
    type: Literal["recipe"] = "recipe"
    title: str
    ingredients: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    prep_note: str = ""


class MapPinCard(BaseModel):
    type: Literal["map_pin"] = "map_pin"
    title: str
    lat: float
    lon: float
    landmark_note: str = ""
    timestamp_sec: float = 0.0


class ComparisonTableCard(BaseModel):
    type: Literal["comparison_table"] = "comparison_table"
    title: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)


class MomentSummaryCard(BaseModel):
    type: Literal["moment_summary"] = "moment_summary"
    title: str
    highlights: list[str] = Field(default_factory=list)


ActionCard = Union[RecipeCard, MapPinCard, ComparisonTableCard, MomentSummaryCard]


class ClipHit(BaseModel):
    video_id: str
    clip_id: str
    filename: str = ""
    media_type: str = "video"
    start_sec: float
    end_sec: float
    best_frame_ts: float | None = None
    thumbnail_path: str | None = None
    why_relevant: str = ""
    score: float = 0.0
    context_tag: str = ""
    lat: float | None = None
    lon: float | None = None


class TraceStep(BaseModel):
    step: int
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
    summary: str = ""


class RecallResponse(BaseModel):
    query: str
    answer: str
    clips: list[ClipHit] = Field(default_factory=list)
    action_card: dict[str, Any] = Field(default_factory=dict)
    trace: list[TraceStep] = Field(default_factory=list)
    query_cost_usd: float = 0.0
    query_tokens: dict[str, int] = Field(default_factory=lambda: {"input": 0, "output": 0})
