"""FastAPI REST API untuk Agentic Campus: Academic Service Intelligence & Care.

Membungkus secara tipis seluruh singleton backend Python (`src/`):
- CampusAgentOrchestrator (LangGraph Multi-Agent)
- SentimentAnalyzer (IndoBERT-v2 + Temperature Scaling)
- CampusRAGRetriever (Hybrid RRF + Cross-Encoder)
- MementoCaseMemory (SQLite WAL + ChromaDB episodic_cases)
- ticket_tool & analytics_tool

Menyediakan static SPA mount otomatis ke `frontend/dist` bila build tersedia
sehingga seluruh aplikasi dapat dijalankan di satu port (`http://localhost:8000`).
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    BASE_DIR,
    CALIBRATION_PATH,
    CLEAN_DATA_PATH,
    DEFAULT_GEMINI_MODEL,
    FASE1_METRICS_PATH,
    FASE2_METRICS_PATH,
    FASE4_AGENT_DETAILS_PATH,
    FASE4_AGENT_METRICS_PATH,
    FASE4_MEMENTO_ABLATION_PATH,
    FASE4_RAG_E2E_METRICS_PATH,
    FASE4_REPORT_PATH,
    HF_CACHE_DIR,
)

# Pastikan cache HuggingFace lokal & quirk transformers 5.27 ditangani sejak awal
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ["USE_HUB_KERNELS"] = "0"
load_dotenv(BASE_DIR / ".env")

from api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    LatencyBreakdown,
    MementoHitItem,
    PolicyReportRequest,
    RagChunkItem,
    SelfCorrectionInfo,
    SentimentPayload,
    TicketApproveRequest,
    TicketRejectRequest,
    TokenUsageInfo,
)
from src.agents.graph import CampusAgentOrchestrator
from src.memory.case_memory import MementoCaseMemory, init_database
from src.rag.retriever import CampusRAGRetriever
from src.tools.analytics_tool import analyze_reviews_batch
from src.tools.ticket_tool import approve_ticket, list_tickets, reject_ticket

app = FastAPI(
    title="Agentic Campus API — UIN SGD Bandung",
    description="REST API untuk sistem Multi-Agent NLP, Advanced RAG, Memento CBR, dan Analitik Akademik.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache ringan untuk hasil batch default 510 ulasan & CSV terakhir yang diunggah admin
_DEFAULT_BATCH_CACHE: dict[str, Any] | None = None
_LAST_UPLOADED_CSV_PATH: str | None = None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_memento() -> MementoCaseMemory:
    init_database()
    mem = MementoCaseMemory.get_instance()
    sql_c, _ = mem.count_cases()
    if sql_c == 0:
        mem.seed_initial_cases()
    return mem


def _format_batch_response(raw: dict[str, Any], source_name: str) -> dict[str, Any]:
    total = int(raw.get("total_ulasan", 0))
    sent_counts = raw.get("sentiment_counts") or {}
    sent_pct = raw.get("sentiment_percentages") or {}
    act_counts = raw.get("action_counts") or {}

    return {
        "kpi": {
            "total_reviews": total,
            "negative_pct": float(sent_pct.get("negatif", 0.0)),
            "negative_count": int(sent_counts.get("negatif", 0)),
            "neutral_pct": float(sent_pct.get("netral", 0.0)),
            "neutral_count": int(sent_counts.get("netral", 0)),
            "positive_pct": float(sent_pct.get("positif", 0.0)),
            "positive_count": int(sent_counts.get("positif", 0)),
            "ikm_proxy": float(raw.get("ikm_proxy_score", 0.0)),
            "ikm_grade": str(raw.get("ikm_grade", "N/A")),
            "avg_likert_proxy": float(raw.get("avg_likert_proxy", 0.0)),
            "escalation_count": int(act_counts.get("PERLU_DITINDAK", 0)),
            "manual_review_count": int(act_counts.get("TINJAU_MANUAL", 0)),
            "normal_count": int(act_counts.get("NORMAL", 0)),
            "latency_ms": float(raw.get("processing_latency_ms", 0.0)),
            "source_name": source_name,
        },
        "by_unit": raw.get("breakdown_by_unit", []),
        "by_servqual": raw.get("breakdown_by_servqual", []),
        "by_aspek": raw.get("breakdown_by_aspek", []),
        "top_10_priority_complaints": raw.get("top_10_priority_complaints")
        or raw.get("top_5_priority_complaints")
        or [],
    }


def _compute_latency_histogram(details_csv: Path) -> list[dict[str, Any]]:
    """Menghitung distribusi histogram latensi aktual langsung dari fase4_agent_details.csv."""
    bins = [
        {"label": "<1 dtk", "min_ms": 0.0, "max_ms": 1000.0, "kind": "fast", "count": 0, "scenarios": []},
        {"label": "1–3 dtk", "min_ms": 1000.0, "max_ms": 3000.0, "kind": "normal", "count": 0, "scenarios": []},
        {"label": "3–5 dtk", "min_ms": 3000.0, "max_ms": 5000.0, "kind": "median", "count": 0, "scenarios": []},
        {"label": "5–10 dtk", "min_ms": 5000.0, "max_ms": 10000.0, "kind": "normal", "count": 0, "scenarios": []},
        {"label": ">15 dtk", "min_ms": 15000.0, "max_ms": 1e9, "kind": "backoff", "count": 0, "scenarios": []},
    ]
    if not details_csv.exists():
        return bins

    df = pd.read_csv(details_csv, encoding="utf-8-sig")
    for _, row in df.iterrows():
        ms = float(row.get("total_ms", 0.0))
        sid = str(row.get("scenario_id", ""))
        placed = False
        for b in bins:
            if b["min_ms"] <= ms < b["max_ms"]:
                b["count"] += 1
                b["scenarios"].append(sid)
                placed = True
                break
        if not placed:
            # Rentang 10–15 detik bila ada dimasukkan ke bin 5–10/ekor terdekat
            bins[-1]["count"] += 1
            bins[-1]["scenarios"].append(sid)

    return [
        {
            "label": b["label"],
            "kind": b["kind"],
            "count": b["count"],
            "scenarios": b["scenarios"],
        }
        for b in bins
    ]


# 1. Health & Live System Status
@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    fase1 = _read_json(FASE1_METRICS_PATH)
    cal = _read_json(CALIBRATION_PATH)
    fase2 = _read_json(FASE2_METRICS_PATH)

    indobert_f1 = float(
        fase1.get("indobert_v2", {}).get("test", {}).get("f1_macro", 0.9220)
    )
    indobert_temp = float(cal.get("temperature", 2.1046))

    # Hitung aktual dari ChromaDB sop_advanced (atau fallback jika retriever belum diinit)
    try:
        rag = CampusRAGRetriever.get_instance()
        rag_chunks = int(rag.col_advanced.count())
    except Exception:
        rag_chunks = int(fase2.get("index_stats", {}).get("sop_advanced_chunks", 124))

    memento = _ensure_memento()
    sql_cases, chroma_cases = memento.count_cases()
    pending_tickets = len(list_tickets(status="PENDING_HUMAN_APPROVAL"))
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    return HealthResponse(
        status="ok",
        indobert_f1=round(indobert_f1, 4),
        indobert_temp=round(indobert_temp, 4),
        rag_chunks=rag_chunks,
        memento_cases=sql_cases,
        memento_chroma=chroma_cases,
        pending_tickets=pending_tickets,
        gemini_model=gemini_model,
    )


# 2. Multi-Agent Chat (Layar 1: Layanan Mahasiswa + Agent X-Ray)
@app.post("/api/chat", response_model=ChatResponse)
def post_chat(req: ChatRequest) -> ChatResponse:
    orchestrator = CampusAgentOrchestrator.get_instance()
    try:
        state = orchestrator.run(
            user_input=req.message,
            session_id=req.session_id,
            mode="mahasiswa",
            use_memento=req.use_memento,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses orkestrasi agen: {exc}")

    sent_raw = state.get("sentiment_result")
    sentiment_payload = (
        SentimentPayload(
            label=str(sent_raw["sentimen"]),
            confidence_raw=float(sent_raw.get("confidence_raw", 0.0)),
            confidence_calibrated=float(sent_raw.get("confidence_calibrated", 0.0)),
            aspek_layanan=str(sent_raw.get("aspek_layanan", "")),
            unit_tujuan=str(sent_raw.get("unit_tujuan", "")),
            dimensi_servqual=str(sent_raw.get("dimensi_servqual", "")),
            rekomendasi_tindakan=str(sent_raw.get("rekomendasi_tindakan", "NORMAL")),
            probabilities=dict(sent_raw.get("probabilities") or {}),
        )
        if sent_raw
        else None
    )

    rag_chunks = [
        RagChunkItem(
            doc_id=str(c.get("doc_id", "")),
            section=str(c.get("section", "")),
            unit=str(c.get("unit", "")),
            score=round(float(c.get("score", 0.0)), 4),
            text=str(c.get("teks", "")),
            rank=int(c.get("rank", idx)),
        )
        for idx, c in enumerate(state.get("rag_chunks") or [], start=1)
    ]

    memento_hits = [
        MementoHitItem(
            case_id=str(m.get("case_id", "")),
            similarity=round(float(m.get("similarity", 0.0)), 4),
            unit_tujuan=str(m.get("unit_tujuan", "")),
            problem_description=str(m.get("problem_description", "")),
            lesson_learned=str(m.get("lesson_learned", "")),
        )
        for m in (state.get("memento_cases") or [])
    ]

    passed = bool(state.get("critique_passed", True))
    rev_count = int(state.get("revision_count", 0))
    sc_status = "REVISED" if (passed and rev_count > 0) else ("PASS" if passed else "MAX_REV")

    lat = state.get("latency_ms") or {}
    tok = state.get("token_usage") or {}

    return ChatResponse(
        run_id=str(state.get("run_id", "")),
        session_id=str(state.get("session_id", req.session_id)),
        response=str(state.get("final_response", "")),
        route=str(state.get("route", "UNKNOWN")),
        sentiment=sentiment_payload,
        pii_redacted=list(state.get("pii_detected") or []),
        redacted_input=str(state.get("redacted_input", req.message)),
        is_blocked=bool(state.get("guardrail_blocked", False)),
        block_reason=str(state.get("guardrail_reason", "")),
        plan_steps=list(state.get("plan_steps") or []),
        search_query=str(state.get("search_query", "")),
        citations=list(state.get("citations") or []),
        rag_chunks=rag_chunks,
        memento_hits=memento_hits,
        ticket=state.get("ticket_draft"),
        self_correction=SelfCorrectionInfo(
            status=sc_status,
            passed=passed,
            revision_count=rev_count,
            feedback=str(state.get("critique_feedback", "")),
        ),
        latency_ms=LatencyBreakdown(
            reasoning_ms=round(float(lat.get("reasoning_ms", 0.0)), 2),
            retrieval_ms=round(float(lat.get("retrieval_ms", 0.0)), 2),
            tool_execution_ms=round(float(lat.get("tool_execution_ms", 0.0)), 2),
            coordination_ms=round(float(lat.get("coordination_ms", 0.0)), 2),
            total_ms=round(float(lat.get("total_ms", 0.0)), 2),
        ),
        token_usage=TokenUsageInfo(
            llm_calls=int(tok.get("llm_calls", 0)),
            prompt_tokens=int(tok.get("prompt_tokens", 0)),
            completion_tokens=int(tok.get("completion_tokens", 0)),
            total_tokens=int(tok.get("total_tokens", 0)),
            estimated_cost_usd=float(tok.get("estimated_cost_usd", 0.0)),
            actual_cost_note=str(tok.get("actual_cost_note", "Rp 0 (Google AI Studio Free Tier)")),
        ),
    )


# 3-5. HITL Tickets Queue (Approve / Reject)
@app.get("/api/tickets")
def get_tickets(
    status: str | None = Query(default=None),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    init_database()
    all_rows = list_tickets(status=None)
    summary = {
        "total": len(all_rows),
        "pending": sum(1 for t in all_rows if t["status"] == "PENDING_HUMAN_APPROVAL"),
        "approved": sum(1 for t in all_rows if t["status"] == "APPROVED"),
        "rejected": sum(1 for t in all_rows if t["status"] == "REJECTED"),
    }

    filtered = all_rows
    if status and status.upper() != "ALL":
        target_status = status.upper()
        filtered = [t for t in filtered if t["status"] == target_status]

    if q and q.strip():
        needle = q.strip().lower()
        filtered = [
            t
            for t in filtered
            if needle in str(t.get("ticket_id", "")).lower()
            or needle in str(t.get("unit_tujuan", "")).lower()
            or needle in str(t.get("aspek_layanan", "")).lower()
            or needle in str(t.get("dimensi_servqual", "")).lower()
            or needle in str(t.get("ringkasan_masalah", "")).lower()
        ]

    enriched: list[dict[str, Any]] = []
    for t in filtered:
        item = dict(t)
        try:
            item["payload"] = json.loads(t["raw_json"])
        except Exception:
            item["payload"] = {}
        enriched.append(item)

    return {"summary": summary, "tickets": enriched}


@app.post("/api/tickets/{ticket_id}/approve")
def post_approve_ticket(ticket_id: str, body: TicketApproveRequest) -> dict[str, Any]:
    try:
        res = approve_ticket(ticket_id=ticket_id, reviewer_note=body.reviewer_note)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menyetujui tiket: {exc}")

    memento = _ensure_memento()
    sql_c, chr_c = memento.count_cases()
    return {
        "ticket": res["ticket"],
        "memento_case_id": res["memento_case_id"],
        "memento_cases": sql_c,
        "memento_chroma": chr_c,
    }


@app.post("/api/tickets/{ticket_id}/reject")
def post_reject_ticket(ticket_id: str, body: TicketRejectRequest) -> dict[str, Any]:
    try:
        updated = reject_ticket(ticket_id=ticket_id, reason=body.reason)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menolak tiket: {exc}")
    return {"ticket": updated}


# 6-7. Memento Episodic Case Memory & Demo Reset
@app.get("/api/memento")
def get_memento() -> dict[str, Any]:
    memento = _ensure_memento()
    cases = memento.list_cases()
    sql_c, chr_c = memento.count_cases()
    return {
        "total": sql_c,
        "chroma_total": chr_c,
        "cases": [
            {
                "case_id": c["case_id"],
                "unit_tujuan": c["unit_tujuan"],
                "aspek_layanan": c["aspek_layanan"],
                "sentimen": c["sentimen"],
                "problem_description": c["problem_description"],
                "lesson_learned": c["lesson_learned"],
                "final_outcome": c["final_outcome"],
                "created_at": c["created_at"],
            }
            for c in cases
        ],
    }


@app.post("/api/demo/reset")
def post_demo_reset() -> dict[str, Any]:
    memento = _ensure_memento()
    info = memento.reset_to_seed_state()
    return {"status": "ok", **info}


# 8-9. Admin Analytics Batch & Policy Report
@app.post("/api/analytics/batch")
async def post_analytics_batch(
    file: UploadFile | None = File(default=None),
    refresh: bool = Query(default=False),
) -> dict[str, Any]:
    global _DEFAULT_BATCH_CACHE, _LAST_UPLOADED_CSV_PATH

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="File CSV kosong.")
        try:
            first_line = raw_bytes.decode("utf-8-sig", errors="replace").splitlines()[0]
            sep = ";" if first_line.count(";") > first_line.count(",") else ","
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, encoding="utf-8-sig")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gagal membaca CSV: {exc}")

        if not any(col.lower() == "teks" for col in df.columns):
            raise HTTPException(
                status_code=400,
                detail=f"Kolom wajib 'teks' tidak ditemukan. Kolom tersedia: {list(df.columns)}",
            )

        # Simpan salinan sementara untuk rute policy-report bila admin lanjut klik Susun Laporan
        if _LAST_UPLOADED_CSV_PATH and Path(_LAST_UPLOADED_CSV_PATH).exists():
            Path(_LAST_UPLOADED_CSV_PATH).unlink(missing_ok=True)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="wb")
        tmp.write(raw_bytes)
        tmp.close()
        _LAST_UPLOADED_CSV_PATH = tmp.name

        raw_res = analyze_reviews_batch(df)
        return _format_batch_response(raw_res, source_name=file.filename or "uploaded.csv")

    # Reset last uploaded CSV ke default saat memuat ulang dataset bawaan
    _LAST_UPLOADED_CSV_PATH = None
    if _DEFAULT_BATCH_CACHE is None or refresh:
        raw_res = analyze_reviews_batch(CLEAN_DATA_PATH)
        _DEFAULT_BATCH_CACHE = _format_batch_response(
            raw_res, source_name="Dataset_UIN_clean.csv"
        )
    return _DEFAULT_BATCH_CACHE


@app.post("/api/analytics/policy-report")
def post_policy_report(body: PolicyReportRequest | None = None) -> dict[str, Any]:
    orchestrator = CampusAgentOrchestrator.get_instance()
    prompt = (
        body.prompt
        if (body and body.prompt and body.prompt.strip())
        else (
            "Susun laporan kebijakan eksekutif berbasis analisis tren sentimen, skor IKM proksi, "
            "pemetaan keluhan per unit layanan, evaluasi 5 dimensi SERVQUAL, dan prioritas penanganan SLA."
        )
    )
    use_memento = body.use_memento if body else True
    csv_arg = (
        _LAST_UPLOADED_CSV_PATH
        if (_LAST_UPLOADED_CSV_PATH and Path(_LAST_UPLOADED_CSV_PATH).exists())
        else str(CLEAN_DATA_PATH)
    )

    try:
        state = orchestrator.run(
            user_input=prompt,
            session_id=f"admin-policy-{uuid.uuid4().hex[:6]}",
            mode="admin",
            csv_path=csv_arg,
            use_memento=use_memento,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Gagal menyusun laporan kebijakan AI: {exc}"
        )

    return {
        "markdown": state.get("final_response", ""),
        "citations": state.get("citations") or [],
        "rag_chunks": [
            {
                "doc_id": c["doc_id"],
                "section": c["section"],
                "unit": c["unit"],
                "score": round(float(c["score"]), 4),
            }
            for c in (state.get("rag_chunks") or [])
        ],
        "latency_ms": state.get("latency_ms") or {},
        "token_usage": state.get("token_usage") or {},
    }


# 10. Evaluation Summary & Markdown Report Download (Layar 4)
@app.get("/api/eval/summary")
def get_eval_summary() -> dict[str, Any]:
    fase1 = _read_json(FASE1_METRICS_PATH)
    fase2 = _read_json(FASE2_METRICS_PATH)
    fase4_rag = _read_json(FASE4_RAG_E2E_METRICS_PATH)
    fase4_agent = _read_json(FASE4_AGENT_METRICS_PATH)
    fase4_memento = _read_json(FASE4_MEMENTO_ABLATION_PATH)
    report_md = (
        FASE4_REPORT_PATH.read_text(encoding="utf-8")
        if FASE4_REPORT_PATH.exists()
        else ""
    )

    histogram = _compute_latency_histogram(FASE4_AGENT_DETAILS_PATH)

    # Susun 4 catatan audit kritis faktual dari EVALUATION_REPORT.md
    critical_notes = [
        {
            "tag": "Validitas",
            "title": "Bias Juri Satu Keluarga Model (Same-Family Judge Bias)",
            "summary": (
                "Penggunaan gemini-3.5-flash-lite sebagai performer sekaligus LLM-as-a-Judge berpotensi "
                "membuat skor rata-rata 9.93/10 dan TCR 100% lebih optimistis. Validasi lanjutan perlu "
                "menggunakan cross-family judge (mis. Claude/GPT) dan evaluasi pakar manusia (BAK/PTIPD)."
            ),
        },
        {
            "tag": "Metrik",
            "title": "Paradoks ROUGE-L (0.1311) / BLEU (0.0364) vs LLM-as-a-Judge (9.67/10)",
            "summary": (
                "Metrik overlap n-gram menghukum laporan eksekutif Markdown terstruktur (heading, bullet, angka per unit) "
                "dibandingkan ringkasan prosa acuan satu paragraf, sehingga evaluasi generatif memerlukan kombinasi "
                "metrik leksikal, faktual (grounding), dan semantik."
            ),
        },
        {
            "tag": "Memori",
            "title": "Interpretasi Jujur Latensi Memento CBR (+22.3 ms Overhead vs Backoff 429)",
            "summary": (
                "Selisih latensi total -9.98 dtk (Memento ON vs OFF) dipengaruhi retry backoff 429 pada MEM03__OFF (57.76 dtk). "
                "Kontribusi ilmiah inti Memento adalah lonjakan konsistensi +3.80/10 (6.20 → 10.00) dan pemanfaatan "
                "lesson learned +40% (60% → 100%) dengan tambahan overhead retrieval lokal hanya +22.3 ms."
            ),
        },
        {
            "tag": "Operasional",
            "title": "Ekor Latensi Free Tier (P95 29.7 dtk) & Efisiensi Konteks Advanced RAG (-46.1%)",
            "summary": (
                "Median latensi warm sangat responsif di 4.44 dtk, namun P95 melonjak ke 29.70 dtk akibat 2 backoff "
                "rate-limit Free Tier (SC06 & SC16). Sementara pada korpus 8 SOP, Advanced RAG memangkas ukuran konteks "
                "46.1% (1.464 vs 2.719 karakter) dan hemat 16.1% token untuk memitigasi Lost in the Middle pada skala besar."
            ),
        },
    ]

    return {
        "fase1": fase1,
        "fase2_rag_retrieval": fase2,
        "fase4_rag_e2e": fase4_rag,
        "fase4_agent": fase4_agent,
        "fase4_memento": fase4_memento,
        "latency_histogram": histogram,
        "critical_notes": critical_notes,
        "report_markdown": report_md,
    }


@app.get("/api/eval/report-download")
def download_eval_report() -> Response:
    if not FASE4_REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="EVALUATION_REPORT.md tidak ditemukan.")
    content = FASE4_REPORT_PATH.read_text(encoding="utf-8")
    return Response(
        content=content.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="EVALUATION_REPORT.md"'
        },
    )


# 11. Optional Static Mount untuk Production SPA (frontend/dist)
_FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if _FRONTEND_DIST.exists() and (_FRONTEND_DIST / "index.html").exists():
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_spa_root() -> FileResponse:
        return FileResponse(str(_FRONTEND_DIST / "index.html"))

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path in ("docs", "redoc", "openapi.json"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = _FRONTEND_DIST / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
