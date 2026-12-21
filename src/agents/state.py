"""Definisi State TypedDict untuk Multi-Agent LangGraph Agentic Campus."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """State bersama antar-node LangGraph dengan Short-Term Memory via MemorySaver."""

    # Identitas eksekusi & input
    session_id: str
    run_id: str
    mode: str  # "auto" | "mahasiswa" | "admin"
    raw_input: str
    csv_path: str | None
    analytics_limit: int | None
    use_memento: bool
    run_start_ts: float

    # Short-Term Memory (dipelihara antar-turn oleh LangGraph MemorySaver per thread_id)
    conversation_history: list[dict[str, str]]

    # Node 1: Input Guardrails
    redacted_input: str
    pii_detected: list[str]
    guardrail_blocked: bool
    guardrail_reason: str

    # Node 2: Orchestrator / Supervisor Planner
    route: str  # "MAHASISWA_SOP" | "MAHASISWA_COMPLAINT" | "ADMIN_ANALYTICS" | "OUT_OF_SCOPE" | "BLOCKED"
    plan_steps: list[str]
    search_query: str
    needs_ticket: bool

    # Worker 1: Sentiment Analyst / Admin Analytics
    sentiment_result: dict[str, Any] | None
    analytics_summary: dict[str, Any] | None

    # Worker 2: Policy RAG + Memento Episodic Memory
    rag_chunks: list[dict[str, Any]]
    rag_latency: dict[str, float]
    memento_cases: list[dict[str, Any]]

    # Worker 3: Resolution Synthesis + JSON Escalation Ticket
    ticket_draft: dict[str, Any] | None
    draft_response: str
    final_response: str
    citations: list[str]

    # Node 6: Self-Correcting Critique Loop
    revision_count: int
    self_corrected: bool
    critique_passed: bool
    critique_feedback: str

    # Telemetri & Audit Trace
    latency_ms: dict[str, float]
    token_usage: dict[str, Any]
    trace_log: list[str]
