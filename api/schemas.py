"""Skema Pydantic v2 untuk request & response REST API Agentic Campus."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    indobert_f1: float
    indobert_temp: float
    rag_chunks: int
    memento_cases: int
    memento_chroma: int
    pending_tickets: int
    gemini_model: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="uin-2026-01", min_length=1, max_length=120)
    use_memento: bool = True


class SentimentPayload(BaseModel):
    label: str
    confidence_raw: float
    confidence_calibrated: float
    aspek_layanan: str
    unit_tujuan: str
    dimensi_servqual: str
    rekomendasi_tindakan: str
    probabilities: dict[str, float] = Field(default_factory=dict)


class RagChunkItem(BaseModel):
    doc_id: str
    section: str
    unit: str
    score: float
    text: str
    rank: int = 1


class MementoHitItem(BaseModel):
    case_id: str
    similarity: float
    unit_tujuan: str
    problem_description: str
    lesson_learned: str


class SelfCorrectionInfo(BaseModel):
    status: str  # "PASS" | "REVISED" | "MAX_REV"
    passed: bool
    revision_count: int
    feedback: str = ""


class LatencyBreakdown(BaseModel):
    reasoning_ms: float = 0.0
    retrieval_ms: float = 0.0
    tool_execution_ms: float = 0.0
    coordination_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsageInfo(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_cost_note: str = "Rp 0 (Google AI Studio Free Tier)"


class ChatResponse(BaseModel):
    run_id: str
    session_id: str
    response: str
    route: str
    sentiment: SentimentPayload | None = None
    pii_redacted: list[str] = Field(default_factory=list)
    redacted_input: str = ""
    is_blocked: bool = False
    block_reason: str = ""
    plan_steps: list[str] = Field(default_factory=list)
    search_query: str = ""
    citations: list[str] = Field(default_factory=list)
    rag_chunks: list[RagChunkItem] = Field(default_factory=list)
    memento_hits: list[MementoHitItem] = Field(default_factory=list)
    ticket: dict[str, Any] | None = None
    self_correction: SelfCorrectionInfo
    latency_ms: LatencyBreakdown
    token_usage: TokenUsageInfo


class TicketApproveRequest(BaseModel):
    reviewer_note: str = ""


class TicketRejectRequest(BaseModel):
    reason: str = ""


class PolicyReportRequest(BaseModel):
    prompt: str | None = None
    use_memento: bool = True
