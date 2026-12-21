"""Perakitan LangGraph Multi-Agent Orchestrator dengan MemorySaver (Short-Term Memory).

Arsitektur:
  START
   -> input_guardrail
       |-- blocked -> finalize -> END
       +-- pass    -> orchestrator (Supervisor Planner)
                       |-- OUT_OF_SCOPE -> worker_resolution_agent -> finalize -> END
                       +-- normal       -> worker_sentiment_analyst
                                        -> worker_policy_rag
                                        -> worker_resolution_agent
                                        -> self_corrector
                                             |-- FAIL & rev < 1 -> worker_resolution_agent (loop)
                                             +-- PASS / max rev -> finalize -> END
"""

from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.agents.nodes import (
    finalize_node,
    input_guardrail_node,
    orchestrator_node,
    self_corrector_node,
    worker_policy_rag_node,
    worker_resolution_agent_node,
    worker_sentiment_analyst_node,
)
from src.agents.state import AgentState
from src.config import MAX_SELF_CORRECTION_REVISIONS, ensure_directories
from src.memory.case_memory import MementoCaseMemory, init_database


def _route_after_guardrail(state: AgentState) -> str:
    return "finalize" if state.get("guardrail_blocked") else "orchestrator"


def _route_after_orchestrator(state: AgentState) -> str:
    if state.get("route") == "OUT_OF_SCOPE":
        return "worker_resolution_agent"
    return "worker_sentiment_analyst"


def _route_after_resolution(state: AgentState) -> str:
    if state.get("route") == "OUT_OF_SCOPE":
        return "finalize"
    return "self_corrector"


def _route_after_self_corrector(state: AgentState) -> str:
    if not state.get("critique_passed") and int(state.get("revision_count", 0)) <= MAX_SELF_CORRECTION_REVISIONS and state.get("final_response") == "":
        return "worker_resolution_agent"
    return "finalize"


def build_agent_graph(checkpointer: Any | None = None) -> Any:
    """Membangun dan mengompilasi StateGraph Multi-Agent LangGraph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("input_guardrail", input_guardrail_node)
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("worker_sentiment_analyst", worker_sentiment_analyst_node)
    workflow.add_node("worker_policy_rag", worker_policy_rag_node)
    workflow.add_node("worker_resolution_agent", worker_resolution_agent_node)
    workflow.add_node("self_corrector", self_corrector_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "input_guardrail")
    workflow.add_conditional_edges(
        "input_guardrail",
        _route_after_guardrail,
        {"finalize": "finalize", "orchestrator": "orchestrator"},
    )
    workflow.add_conditional_edges(
        "orchestrator",
        _route_after_orchestrator,
        {
            "worker_resolution_agent": "worker_resolution_agent",
            "worker_sentiment_analyst": "worker_sentiment_analyst",
        },
    )
    workflow.add_edge("worker_sentiment_analyst", "worker_policy_rag")
    workflow.add_edge("worker_policy_rag", "worker_resolution_agent")
    workflow.add_conditional_edges(
        "worker_resolution_agent",
        _route_after_resolution,
        {"finalize": "finalize", "self_corrector": "self_corrector"},
    )
    workflow.add_conditional_edges(
        "self_corrector",
        _route_after_self_corrector,
        {
            "worker_resolution_agent": "worker_resolution_agent",
            "finalize": "finalize",
        },
    )
    workflow.add_edge("finalize", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=memory)


class CampusAgentOrchestrator:
    """Fasad tingkat tinggi untuk menjalankan Multi-Agent LangGraph Agentic Campus."""

    _instance: CampusAgentOrchestrator | None = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> CampusAgentOrchestrator:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, seed_memento: bool = True) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            ensure_directories()
            init_database()
            self.checkpointer = MemorySaver()
            self.graph = build_agent_graph(checkpointer=self.checkpointer)
            if seed_memento:
                MementoCaseMemory.get_instance().seed_initial_cases()
            self._initialized = True

    @classmethod
    def get_instance(cls) -> CampusAgentOrchestrator:
        """Mengembalikan instance singleton CampusAgentOrchestrator."""
        return cls()

    @classmethod
    def reset_instance(cls) -> None:
        """Mereset singleton (khusus keperluan pengujian)."""
        with cls._lock:
            cls._instance = None
            cls._initialized = False

    def run(
        self,
        user_input: str,
        session_id: str = "default",
        mode: str = "auto",
        csv_path: str | None = None,
        analytics_limit: int | None = None,
        use_memento: bool = True,
    ) -> dict[str, Any]:
        """Menjalankan 1 siklus orkestrasi Multi-Agent pada `session_id` (Short-Term Memory)."""
        run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"

        # Reset seluruh field transien per-turn; JANGAN timpa `conversation_history`
        # agar MemorySaver mempertahankan riwayat turn sebelumnya untuk thread_id yang sama!
        turn_state: AgentState = {
            "session_id": str(session_id),
            "run_id": run_id,
            "mode": str(mode),
            "raw_input": str(user_input or ""),
            "csv_path": str(csv_path) if csv_path else None,
            "analytics_limit": analytics_limit,
            "use_memento": bool(use_memento),
            "run_start_ts": time.perf_counter(),
            "redacted_input": "",
            "pii_detected": [],
            "guardrail_blocked": False,
            "guardrail_reason": "",
            "route": "",
            "plan_steps": [],
            "search_query": "",
            "needs_ticket": False,
            "sentiment_result": None,
            "analytics_summary": None,
            "rag_chunks": [],
            "rag_latency": {},
            "memento_cases": [],
            "ticket_draft": None,
            "draft_response": "",
            "final_response": "",
            "citations": [],
            "revision_count": 0,
            "self_corrected": False,
            "critique_passed": False,
            "critique_feedback": "",
            "latency_ms": {
                "reasoning_ms": 0.0,
                "retrieval_ms": 0.0,
                "tool_execution_ms": 0.0,
                "coordination_ms": 0.0,
                "total_ms": 0.0,
            },
            "token_usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "llm_calls": 0,
                "actual_cost_note": "Rp 0 (Google AI Studio Free Tier)",
            },
            "trace_log": [],
        }

        config = {"configurable": {"thread_id": str(session_id)}}
        final_state = self.graph.invoke(turn_state, config=config)
        return dict(final_state)
