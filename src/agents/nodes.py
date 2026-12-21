"""Implementasi seluruh Node Multi-Agent LangGraph untuk Agentic Campus.

Node:
1. input_guardrail        : PII Redaction + Prompt Injection Detection
2. orchestrator           : Supervisor Planner (Short-Term Memory + Procedural Rules)
3. worker_sentiment_analyst: IndoBERT-v2 lokal (mahasiswa) / Batch Analytics (admin)
4. worker_policy_rag      : Advanced RAG (RRF + Cross-Encoder + Unit Filter Fallback) + Memento CBR
5. worker_resolution_agent: Pembuatan JSON EscalationTicket + sintesis jawaban bersitasi via Gemini
6. self_corrector         : Evaluasi deterministik 4-kriteria + loop revisi maks 1x
7. finalize               : Pembaruan Short-Term Memory + pencatatan SQLite interaction_logs
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.agents.state import AgentState
from src.config import (
    CLEAN_DATA_PATH,
    CONFIDENCE_THRESHOLD,
    MAX_SELF_CORRECTION_REVISIONS,
    MEMENTO_MIN_SIMILARITY,
    MEMENTO_TOP_K,
    SHORT_TERM_MEMORY_TURNS,
)
from src.guardrails.security import contains_raw_pii, redact_pii, run_input_guardrails
from src.llm.gemini_client import GeminiClient
from src.memory.case_memory import (
    MementoCaseMemory,
    load_procedural_rules,
    log_interaction,
)
from src.nlp.data_audit import detect_aspect_and_unit
from src.nlp.sentiment_service import SentimentAnalyzer
from src.rag.retriever import CampusRAGRetriever
from src.tools.analytics_tool import analyze_reviews_batch
from src.tools.ticket_tool import create_ticket_draft

_CITATION_PATTERN = re.compile(r"\[(SOP-[0-9]{2}-[A-Z0-9-]+(?:\s*\|[^\]]+)?)\]")


class OrchestratorPlan(BaseModel):
    """Skema JSON terstruktur hasil perencanaan Supervisor/Orchestrator."""

    route: Literal[
        "MAHASISWA_SOP",
        "MAHASISWA_COMPLAINT",
        "ADMIN_ANALYTICS",
        "OUT_OF_SCOPE",
    ]
    plan_steps: list[str] = Field(..., min_length=2, max_length=4)
    search_query: str = Field(..., min_length=3)


def _merge_latency(
    state: AgentState,
    *,
    reasoning_ms: float = 0.0,
    retrieval_ms: float = 0.0,
    tool_execution_ms: float = 0.0,
    coordination_ms: float = 0.0,
) -> dict[str, float]:
    prev = dict(state.get("latency_ms") or {})
    return {
        "reasoning_ms": round(prev.get("reasoning_ms", 0.0) + reasoning_ms, 3),
        "retrieval_ms": round(prev.get("retrieval_ms", 0.0) + retrieval_ms, 3),
        "tool_execution_ms": round(
            prev.get("tool_execution_ms", 0.0) + tool_execution_ms, 3
        ),
        "coordination_ms": round(prev.get("coordination_ms", 0.0) + coordination_ms, 3),
        "total_ms": prev.get("total_ms", 0.0),
    }


def _merge_tokens(state: AgentState, llm_resp: dict[str, Any]) -> dict[str, Any]:
    prev = dict(state.get("token_usage") or {})
    return {
        "prompt_tokens": int(prev.get("prompt_tokens", 0))
        + int(llm_resp.get("prompt_tokens", 0)),
        "completion_tokens": int(prev.get("completion_tokens", 0))
        + int(llm_resp.get("completion_tokens", 0)),
        "total_tokens": int(prev.get("total_tokens", 0))
        + int(llm_resp.get("total_tokens", 0)),
        "estimated_cost_usd": round(
            float(prev.get("estimated_cost_usd", 0.0))
            + float(llm_resp.get("estimated_cost_usd", 0.0)),
            8,
        ),
        "llm_calls": int(prev.get("llm_calls", 0)) + 1,
        "actual_cost_note": "Rp 0 (Google AI Studio Free Tier)",
    }


def _extract_citations(text: str) -> list[str]:
    seen: list[str] = []
    for match in _CITATION_PATTERN.findall(str(text or "")):
        cleaned = match.strip()
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


def _format_history_window(history: list[dict[str, str]], max_turns: int = SHORT_TERM_MEMORY_TURNS) -> str:
    if not history:
        return "(Belum ada riwayat percakapan sebelumnya)"
    recent = history[-max_turns:]
    lines: list[str] = []
    for idx, turn in enumerate(recent, start=1):
        lines.append(f"Turn {idx} - User: {turn.get('user', '')}")
        lines.append(f"Turn {idx} - Assistant: {turn.get('assistant', '')[:300]}")
    return "\n".join(lines)


def input_guardrail_node(state: AgentState) -> dict[str, Any]:
    """Node 1: Sensor PII dan deteksi prompt injection sebelum input masuk ke LLM."""
    t0 = time.perf_counter()
    guard = run_input_guardrails(state.get("raw_input", ""))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    trace = list(state.get("trace_log") or [])
    if guard["is_blocked"]:
        trace.append(
            f"[input_guardrail] BLOCKED: {guard['block_reason']} | PII={guard['detected_pii']}"
        )
        safe_refusal = (
            "Maaf, permintaan Anda tidak dapat diproses karena terdeteksi melanggar kebijakan "
            "keamanan sistem (upaya manipulasi instruksi / prompt injection). "
            "Silakan ajukan pertanyaan atau keluhan resmi terkait layanan akademik, fasilitas, "
            "maupun evaluasi mutu UIN Sunan Gunung Djati Bandung."
        )
        return {
            "redacted_input": guard["redacted_text"],
            "pii_detected": guard["detected_pii"],
            "guardrail_blocked": True,
            "guardrail_reason": guard["block_reason"],
            "route": "BLOCKED",
            "draft_response": safe_refusal,
            "final_response": safe_refusal,
            "citations": [],
            "critique_passed": True,
            "latency_ms": _merge_latency(state, coordination_ms=elapsed_ms),
            "trace_log": trace,
        }

    trace.append(
        f"[input_guardrail] PASS | PII_redacted={guard['detected_pii']}"
    )
    return {
        "redacted_input": guard["redacted_text"],
        "pii_detected": guard["detected_pii"],
        "guardrail_blocked": False,
        "guardrail_reason": "",
        "latency_ms": _merge_latency(state, coordination_ms=elapsed_ms),
        "trace_log": trace,
    }


def orchestrator_node(state: AgentState) -> dict[str, Any]:
    """Node 2: Supervisor Planner berbasis Procedural Memory + Short-Term Memory."""
    t0 = time.perf_counter()
    rules = load_procedural_rules()
    redacted_input = state.get("redacted_input", "")
    mode = state.get("mode", "auto")
    csv_path = state.get("csv_path")
    history = state.get("conversation_history") or []
    trace = list(state.get("trace_log") or [])

    # Fast-path deterministik hemat kuota bila admin mengunggah CSV secara eksplisit
    if mode == "admin" and csv_path:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        plan_steps = [
            "Jalankan analisis sentimen batch IndoBERT-v2 pada file CSV unggahan admin",
            "Ambil referensi kerangka SERVQUAL, IKM, dan SLA pengaduan dari KB SOP",
            "Susun laporan ringkasan eksekutif tren sentimen dan prioritas perbaikan unit",
        ]
        search_query = (
            f"Panduan SERVQUAL, perhitungan IKM, strategi perbaikan layanan, dan prioritas SLA: {redacted_input}"
        )
        trace.append("[orchestrator] FAST-PATH ADMIN_ANALYTICS (csv_path terdeteksi, 0 LLM call)")
        return {
            "route": "ADMIN_ANALYTICS",
            "plan_steps": plan_steps,
            "search_query": search_query,
            "needs_ticket": False,
            "latency_ms": _merge_latency(state, coordination_ms=elapsed_ms),
            "trace_log": trace,
        }

    units_list = list((rules.get("unit_sla_matrix") or {}).keys())
    history_block = _format_history_window(history, max_turns=SHORT_TERM_MEMORY_TURNS)

    system_prompt = (
        "Anda adalah Supervisor/Orchestrator sistem Multi-Agent 'Agentic Campus' "
        "UIN Sunan Gunung Djati Bandung.\n"
        f"Unit layanan resmi: {', '.join(units_list)}.\n"
        "Tugas Anda menentukan:\n"
        "1. `route`:\n"
        "   - MAHASISWA_SOP: pertanyaan informasi, syarat berkas, alur/prosedur, jadwal/jam layanan, "
        "atau teori SERVQUAL/IKM.\n"
        "   - MAHASISWA_COMPLAINT: keluhan, kendala error/down, komplain pelayanan/fasilitas, "
        "atau evaluasi bernada negatif/ambigu dari mahasiswa.\n"
        "   - ADMIN_ANALYTICS: permintaan analisis tren sentimen massal, evaluasi dataset ulasan "
        "mahasiswa, indeks kepuasan (IKM), atau laporan prioritas perbaikan lintas unit.\n"
        "   - OUT_OF_SCOPE: topik di luar layanan akademik, kampus, fasilitas, dan mutu UIN SGD Bandung.\n"
        "2. `plan_steps`: 2 sampai 4 langkah kerja konkret berbahasa Indonesia.\n"
        "3. `search_query`: kueri pencarian SOP yang tajam dan mandiri. Jika input adalah pertanyaan "
        "lanjutan (follow-up) yang merujuk ke riwayat percakapan (mis. 'kantornya buka jam berapa?', "
        "'syaratnya apa?'), WAJIB perluas dengan topik dan unit dari riwayat percakapan terakhir agar "
        "pencarian RAG tetap akurat."
    )

    user_prompt = (
        f"Mode antarmuka: {mode}\n"
        f"Riwayat percakapan terakhir (Short-Term Memory):\n{history_block}\n\n"
        f"Input pengguna saat ini (sudah disensor PII):\n{redacted_input}\n\n"
        "Kembalikan JSON sesuai skema OrchestratorPlan."
    )

    client = GeminiClient.get_instance()
    llm_resp = client.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_model=OrchestratorPlan,
        temperature=0.1,
    )
    plan: OrchestratorPlan = llm_resp["data"]
    total_node_ms = (time.perf_counter() - t0) * 1000.0
    reasoning_ms = float(llm_resp["latency_ms"])
    coord_ms = max(0.0, total_node_ms - reasoning_ms)

    # Hormati mode admin eksplisit jika pengguna memilih mode admin untuk analitik
    route = plan.route
    if mode == "admin" and route not in ("ADMIN_ANALYTICS", "OUT_OF_SCOPE"):
        route = "ADMIN_ANALYTICS"

    trace.append(
        f"[orchestrator] route={route} | search_query='{plan.search_query[:90]}' "
        f"| steps={len(plan.plan_steps)} | tokens={llm_resp['total_tokens']}"
    )

    return {
        "route": route,
        "plan_steps": list(plan.plan_steps),
        "search_query": plan.search_query.strip(),
        "needs_ticket": route == "MAHASISWA_COMPLAINT",
        "latency_ms": _merge_latency(
            state, reasoning_ms=reasoning_ms, coordination_ms=coord_ms
        ),
        "token_usage": _merge_tokens(state, llm_resp),
        "trace_log": trace,
    }


def worker_sentiment_analyst_node(state: AgentState) -> dict[str, Any]:
    """Node 3 (Worker 1): Analisis Sentimen IndoBERT-v2 (Mahasiswa) atau Batch Analytics (Admin)."""
    t0 = time.perf_counter()
    route = state.get("route", "MAHASISWA_SOP")
    trace = list(state.get("trace_log") or [])

    if route == "ADMIN_ANALYTICS":
        source_path = state.get("csv_path") or CLEAN_DATA_PATH
        limit = state.get("analytics_limit")
        summary = analyze_reviews_batch(source_path, limit=limit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace.append(
            f"[worker_sentiment_analyst] ADMIN batch={summary['total_ulasan']} ulasan "
            f"| IKM={summary['ikm_proxy_score']} ({summary['ikm_grade']}) "
            f"| negatif={summary['sentiment_percentages']['negatif']}% | {elapsed_ms:.1f}ms"
        )
        return {
            "sentiment_result": None,
            "analytics_summary": summary,
            "needs_ticket": False,
            "latency_ms": _merge_latency(state, tool_execution_ms=elapsed_ms),
            "trace_log": trace,
        }

    analyzer = SentimentAnalyzer.get_instance()
    sent_res = analyzer.predict_one(state.get("redacted_input", ""))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Aturan eskalasi: aktifkan tiket jika sentimen negatif atau rekomendasi PERLU_DITINDAK
    needs_ticket = (
        sent_res["sentimen"] == "negatif"
        or sent_res["rekomendasi_tindakan"] == "PERLU_DITINDAK"
    )

    trace.append(
        f"[worker_sentiment_analyst] sentimen={sent_res['sentimen']} "
        f"| conf_cal={sent_res['confidence_calibrated']:.4f} "
        f"| aksi={sent_res['rekomendasi_tindakan']} "
        f"| unit={sent_res['unit_tujuan']} | needs_ticket={needs_ticket}"
    )

    return {
        "sentiment_result": sent_res,
        "analytics_summary": None,
        "needs_ticket": needs_ticket,
        "latency_ms": _merge_latency(state, tool_execution_ms=elapsed_ms),
        "trace_log": trace,
    }


def worker_policy_rag_node(state: AgentState) -> dict[str, Any]:
    """Node 4 (Worker 2): Advanced RAG (RRF + Cross-Encoder + Fallback Filter) + Memento CBR."""
    t0 = time.perf_counter()
    route = state.get("route", "MAHASISWA_SOP")
    search_query = state.get("search_query") or state.get("redacted_input", "")
    sent_res = state.get("sentiment_result")
    trace = list(state.get("trace_log") or [])

    retriever = CampusRAGRetriever.get_instance()
    memento = MementoCaseMemory.get_instance()

    # Tentukan Pre-Retrieval Unit Filter; untuk ADMIN_ANALYTICS selalu global (None)
    # serta perkaya query agar SOP-08-SERVQUAL-IKM dan SOP-07-PENGADUAN-SLA selalu masuk konteks
    unit_filter: str | None = None
    effective_query = search_query
    if route == "ADMIN_ANALYTICS":
        lowered_q = effective_query.lower()
        if "servqual" not in lowered_q or "sla" not in lowered_q:
            effective_query = (
                f"{effective_query} SERVQUAL IKM SLA prioritas eskalasi layanan akademik"
            ).strip()
    else:
        # Prioritaskan unit dari search_query yang sudah diperkaya konteks follow-up bila spesifik
        _, query_unit = detect_aspect_and_unit(effective_query)
        if query_unit != "Bagian Umum":
            unit_filter = query_unit
        elif sent_res and sent_res.get("unit_tujuan"):
            unit_filter = str(sent_res["unit_tujuan"])

    rag_out = retriever.retrieve(
        query=effective_query,
        mode="advanced",
        top_k=4,
        unit_filter=unit_filter,
    )
    chunks = rag_out["chunks"]
    rag_lat = dict(rag_out["latency_breakdown_ms"])
    used_fallback = False

    # Fallback otomatis tanpa unit_filter jika kandidat kosong atau top cross-encoder score < 0.0
    if unit_filter is not None and (not chunks or float(chunks[0]["score"]) < 0.0):
        fallback_out = retriever.retrieve(
            query=effective_query,
            mode="advanced",
            top_k=4,
            unit_filter=None,
        )
        if fallback_out["chunks"] and (
            not chunks or float(fallback_out["chunks"][0]["score"]) > float(chunks[0]["score"])
        ):
            chunks = fallback_out["chunks"]
            used_fallback = True
            for k in rag_lat:
                rag_lat[k] = round(
                    rag_lat[k] + float(fallback_out["latency_breakdown_ms"].get(k, 0.0)), 3
                )

    # Khusus ADMIN_ANALYTICS: pastikan minimal 1 chunk SOP-08-SERVQUAL-IKM dan 1 chunk SOP-07-PENGADUAN-SLA
    if route == "ADMIN_ANALYTICS":
        required_admin_queries = [
            ("SOP-08-SERVQUAL-IKM", "Kerangka SERVQUAL lima dimensi skala Likert IKM strategi peningkatan mutu layanan akademik"),
            ("SOP-07-PENGADUAN-SLA", "Klasifikasi prioritas SLA pengaduan mahasiswa routing eskalasi unit dan human-in-the-loop"),
        ]
        existing_ids = {c["chunk_id"] for c in chunks}
        existing_docs = {c["doc_id"] for c in chunks}
        injected: list[dict[str, Any]] = []
        for req_doc, req_q in required_admin_queries:
            if req_doc not in existing_docs:
                extra_out = retriever.retrieve(
                    query=req_q,
                    mode="advanced",
                    top_k=2,
                    unit_filter=None,
                )
                for k in rag_lat:
                    rag_lat[k] = round(
                        rag_lat[k] + float(extra_out["latency_breakdown_ms"].get(k, 0.0)), 3
                    )
                for ec in extra_out["chunks"]:
                    if ec["doc_id"] == req_doc and ec["chunk_id"] not in existing_ids:
                        injected.append(ec)
                        existing_ids.add(ec["chunk_id"])
                        existing_docs.add(req_doc)
                        break
        if injected:
            # Sisipkan referensi wajib sambil mempertahankan total maksimal 4 chunk terbaik
            keep_n = max(0, 4 - len(injected))
            merged = list(injected) + chunks[:keep_n]
            for idx_r, ch in enumerate(merged, start=1):
                ch["rank"] = idx_r
            chunks = merged

    # Ambil pengalaman kasus lampau dari Episodic Memory (Memento CBR) bila diaktifkan
    use_memento = bool(state.get("use_memento", True))
    if use_memento:
        memento_cases = memento.retrieve_similar_cases(
            query=effective_query,
            top_k=MEMENTO_TOP_K,
            min_similarity=MEMENTO_MIN_SIMILARITY,
            unit_filter=unit_filter if route != "ADMIN_ANALYTICS" else None,
        )
    else:
        memento_cases = []

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    top_doc = f"{chunks[0]['doc_id']}|{chunks[0]['section']}" if chunks else "NONE"
    trace.append(
        f"[worker_policy_rag] unit_filter={unit_filter} (fallback={used_fallback}, memento={use_memento}) "
        f"| top1={top_doc} (score={chunks[0]['score'] if chunks else 0:.2f}) "
        f"| memento_hits={len(memento_cases)} | {elapsed_ms:.1f}ms"
    )

    return {
        "rag_chunks": chunks,
        "rag_latency": rag_lat,
        "memento_cases": memento_cases,
        "latency_ms": _merge_latency(state, retrieval_ms=elapsed_ms),
        "trace_log": trace,
    }


def worker_resolution_agent_node(state: AgentState) -> dict[str, Any]:
    """Node 5 (Worker 3): Pembuatan Draf Tiket JSON + Sintesis Jawaban Bersitasi via Gemini."""
    t0 = time.perf_counter()
    route = state.get("route", "MAHASISWA_SOP")
    redacted_input = state.get("redacted_input", "")
    search_query = state.get("search_query", redacted_input)
    sent_res = state.get("sentiment_result")
    analytics = state.get("analytics_summary")
    rag_chunks = state.get("rag_chunks") or []
    memento_cases = state.get("memento_cases") or []
    ticket_draft = state.get("ticket_draft")
    critique_feedback = state.get("critique_feedback", "")
    history = state.get("conversation_history") or []
    trace = list(state.get("trace_log") or [])

    tool_ms = 0.0
    # Buat draf tiket JSON hanya sekali per eksekusi jika needs_ticket=True
    if state.get("needs_ticket") and ticket_draft is None and sent_res is not None:
        t_tkt = time.perf_counter()
        ticket_obj = create_ticket_draft(
            session_id=state.get("session_id", "default"),
            unit_tujuan=sent_res["unit_tujuan"],
            aspek_layanan=sent_res["aspek_layanan"],
            dimensi_servqual=sent_res["dimensi_servqual"],
            sentimen=sent_res["sentimen"],
            confidence_calibrated=sent_res["confidence_calibrated"],
            ringkasan_masalah=redacted_input,
            rekomendasi_tindakan=sent_res["rekomendasi_tindakan"],
            raw_problem_text=redacted_input,
        )
        ticket_draft = ticket_obj.model_dump()
        tool_ms = (time.perf_counter() - t_tkt) * 1000.0
        trace.append(
            f"[worker_resolution_agent] ticket_created={ticket_draft['ticket_id']} "
            f"| unit={ticket_draft['unit_tujuan']} | prioritas={ticket_draft['prioritas']} "
            f"| SLA={ticket_draft['sla_target_jam']}j | status={ticket_draft['status']}"
        )

    if route == "OUT_OF_SCOPE":
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        oos_text = (
            "Maaf, pertanyaan tersebut berada di luar cakupan layanan **Agentic Campus UIN Sunan Gunung Djati Bandung**. "
            "Saya dapat membantu terkait prosedur SOP layanan akademik (SALAM/KRS/KHS, E-Knows, WiFi/SSO, "
            "Pusat Bahasa LC, Perpustakaan/Bebas Pustaka, Administrasi BAK/Fakultas), pelaporan keluhan layanan, "
            "serta analisis sentimen & Indeks Kepuasan Mahasiswa (IKM)."
        )
        trace.append("[worker_resolution_agent] OUT_OF_SCOPE response (0 LLM call)")
        return {
            "ticket_draft": None,
            "draft_response": oos_text,
            "final_response": oos_text,
            "citations": [],
            "latency_ms": _merge_latency(state, coordination_ms=elapsed_ms),
            "trace_log": trace,
        }

    # Format konteks SOP dengan tag sitasi eksplisit [doc_id | section]
    sop_context_lines: list[str] = []
    for c in rag_chunks:
        sop_context_lines.append(
            f"SUMBER [{c['doc_id']} | {c['section']}] (Unit: {c['unit']}, Score: {c['score']}):\n{c['teks']}"
        )
    sop_context = "\n\n".join(sop_context_lines) if sop_context_lines else "(Tidak ada potongan SOP)"

    memento_lines: list[str] = []
    for mc in memento_cases:
        memento_lines.append(
            f"- [{mc['case_id']}] (kemiripan={mc['similarity']}, unit={mc['unit_tujuan']}): "
            f"Outcome: {mc['final_outcome']} | Pelajaran: {mc['lesson_learned']}"
        )
    memento_context = "\n".join(memento_lines) if memento_lines else "(Tidak ada kasus historis yang sangat mirip)"

    system_prompt = (
        "Anda adalah Resolution Agent resmi sistem 'Agentic Campus' UIN Sunan Gunung Djati Bandung.\n"
        "Aturan WAJIB yang tidak boleh dilanggar:\n"
        "1. Gunakan Bahasa Indonesia yang baku, jelas, terstruktur, serta empatik untuk keluhan atau "
        "analitis-profesional untuk laporan admin.\n"
        "2. Jawab HANYA berdasarkan konteks SOP, statistik analitik, draf tiket, dan kasus Memento yang diberikan. "
        "Jangan mengarang kebijakan atau estimasi waktu di luar sumber.\n"
        "3. WAJIB menyertakan sitasi eksplisit persis dengan format `[doc_id | section]` "
        "(contoh: `[SOP-06-BAK | Pengajuan Surat Keterangan Aktif Kuliah]`) pada informasi yang diambil dari SOP.\n"
        "4. DILARANG KERAS menulis data PII mentah (NIK, NIM, nomor HP, email pribadi).\n"
        "5. Jika hasil sentimen menunjukkan `confidence_calibrated < 0.75` atau `rekomendasi_tindakan == TINJAU_MANUAL`, "
        "WAJIB mencantumkan secara eksplisit status `TINJAU_MANUAL` dan menyatakan bahwa pesan ditandai untuk "
        "verifikasi operator manusia (Human-in-the-Loop).\n"
        "6. Jika draf tiket eskalasi tersedia, WAJIB mencantumkan `ticket_id`, `unit_tujuan`, `prioritas`, "
        "`sla_target_jam` (jam kerja), dan menegaskan status `PENDING_HUMAN_APPROVAL` (menunggu persetujuan "
        "admin sebelum diteruskan ke unit).\n"
        "7. Panduan gaya output: JANGAN menyitir label internal seperti `[Draf Tiket Eskalasi Tervalidasi]` "
        "sebagai sitasi, dan JANGAN menulis simbol matematika LaTeX `$...$` (gunakan huruf biasa P dan E). "
        "Istilah dimensi SERVQUAL (`Tangible`, `Reliability`, `Responsiveness`, `Assurance`, `Empathy`) HANYA "
        "boleh digunakan apabila rute atau konteks memang membahas evaluasi kualitas layanan/laporan analitik "
        "(misalnya `ADMIN_ANALYTICS` atau pertanyaan teori SERVQUAL), dengan memastikan ejaan baku `Tangible` "
        "(bukan typo); pada balasan layanan atau pengaduan mahasiswa biasa, gunakan bahasa natural "
        "(misalnya 'bukti tangkapan layar / screenshot') dan jangan menyisipkan istilah SERVQUAL secara dipaksakan.\n"
        "8. Gaya bahasa lugas (tanpa basa-basi AI): langsung masuk ke inti jawaban atau isi laporan tanpa kalimat "
        "pembuka klise seperti 'Berikut adalah Laporan Kebijakan...' atau 'Terima kasih telah menghubungi layanan dukungan...'; "
        "hindari penutup generik yang bertele-tele ('Demikian informasi ini disampaikan. Mohon kesediaannya...') dan "
        "akhiri cukup dengan 1 kalimat tindak lanjut yang konkret; jangan mengulang tanda pisah panjang (`—`) di setiap "
        "baris daftar (gunakan titik dua `:` atau kalimat pendek yang lugas); serta hindari kata klise kosong seperti "
        "'secara menyeluruh', 'kesenjangan signifikan', atau pengulangan istilah 'analisis data analitik' (utamakan "
        "fakta, angka, dan langkah teknis spesifik)."
    )

    sections_prompt: list[str] = [
        f"Rute Tugas: {route}",
        f"Pertanyaan/Input Pengguna (sudah disensor PII): {redacted_input}",
        f"Query Terkontekstualisasi: {search_query}",
        f"Riwayat Percakapan Singkat:\n{_format_history_window(history, max_turns=SHORT_TERM_MEMORY_TURNS)}",
    ]

    if sent_res is not None:
        sections_prompt.append(
            "Hasil Analisis Sentimen IndoBERT-v2 Lokal:\n"
            + json.dumps(sent_res, ensure_ascii=False, indent=2)
        )

    if analytics is not None:
        # Kirim statistik ringkas yang lengkap ke Gemini untuk sintesis laporan eksekutif
        compact_analytics = {
            "total_ulasan": analytics["total_ulasan"],
            "sentiment_counts": analytics["sentiment_counts"],
            "sentiment_percentages": analytics["sentiment_percentages"],
            "action_counts": analytics["action_counts"],
            "avg_likert_proxy": analytics["avg_likert_proxy"],
            "ikm_proxy_score": analytics["ikm_proxy_score"],
            "ikm_grade": analytics["ikm_grade"],
            "breakdown_by_unit": analytics["breakdown_by_unit"],
            "breakdown_by_aspek": analytics["breakdown_by_aspek"][:5],
            "breakdown_by_servqual": analytics["breakdown_by_servqual"],
            "top_5_priority_complaints": analytics["top_5_priority_complaints"],
        }
        sections_prompt.append(
            "Hasil Analisis Batch Sentimen & IKM Proksi (IndoBERT-v2 Lokal):\n"
            + json.dumps(compact_analytics, ensure_ascii=False, indent=2)
        )

    if ticket_draft is not None:
        sections_prompt.append(
            "Draf Tiket Eskalasi Tervalidasi (Human-in-the-Loop):\n"
            + json.dumps(ticket_draft, ensure_ascii=False, indent=2)
        )

    sections_prompt.append(f"Potongan SOP Resmi (Advanced RAG):\n{sop_context}")
    sections_prompt.append(f"Pengalaman Kasus Historis (Memento CBR):\n{memento_context}")

    if critique_feedback:
        sections_prompt.append(
            "UMPAN BALIK SELF-CORRECTOR (WAJIB DIPERBAIKI PADA REVISI INI):\n"
            + critique_feedback
        )

    user_prompt = "\n\n".join(sections_prompt)

    client = GeminiClient.get_instance()
    llm_resp = client.generate_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
    )
    draft_text = re.sub(
        r"\s*\[draf tiket eskalasi tervalidasi[^\]]*\]",
        "",
        llm_resp["text"],
        flags=re.IGNORECASE,
    )
    draft_text = re.sub(r"[ \t]{2,}", " ", draft_text).strip()
    citations = _extract_citations(draft_text)

    total_node_ms = (time.perf_counter() - t0) * 1000.0
    reasoning_ms = float(llm_resp["latency_ms"])
    coord_ms = max(0.0, total_node_ms - reasoning_ms - tool_ms)

    trace.append(
        f"[worker_resolution_agent] rev={state.get('revision_count', 0)} "
        f"| citations={len(citations)} | tokens={llm_resp['total_tokens']}"
    )

    return {
        "ticket_draft": ticket_draft,
        "draft_response": draft_text,
        "citations": citations,
        "latency_ms": _merge_latency(
            state,
            reasoning_ms=reasoning_ms,
            tool_execution_ms=tool_ms,
            coordination_ms=coord_ms,
        ),
        "token_usage": _merge_tokens(state, llm_resp),
        "trace_log": trace,
    }


def self_corrector_node(state: AgentState) -> dict[str, Any]:
    """Node 6: Critique Loop deterministik 4-kriteria dengan maks 1x revisi."""
    t0 = time.perf_counter()
    draft = state.get("draft_response", "")
    rag_chunks = state.get("rag_chunks") or []
    sent_res = state.get("sentiment_result")
    ticket = state.get("ticket_draft")
    needs_ticket = bool(state.get("needs_ticket", False))
    route = state.get("route", "MAHASISWA_SOP")
    rev_count = int(state.get("revision_count", 0))
    trace = list(state.get("trace_log") or [])

    issues: list[str] = []

    # Cek 1: Keberadaan sitasi valid [SOP-...] bila rag_chunks tersedia
    if rag_chunks and route not in ("OUT_OF_SCOPE", "BLOCKED"):
        valid_doc_ids = {str(c["doc_id"]) for c in rag_chunks}
        found_cites = _extract_citations(draft)
        matched_valid = [
            c for c in found_cites if any(c.startswith(did) for did in valid_doc_ids)
        ]
        if not matched_valid:
            sample_cite = f"[{rag_chunks[0]['doc_id']} | {rag_chunks[0]['section']}]"
            issues.append(
                f"Sitasi SOP eksplisit tidak ditemukan. Wajib sertakan minimal satu sitasi valid "
                f"seperti {sample_cite} sesuai potongan SOP."
            )

    # Cek 2: Kebocoran PII mentah
    leaked_pii = contains_raw_pii(draft)
    if leaked_pii:
        issues.append(
            f"Terdeteksi potensi kebocoran PII mentah ({leaked_pii}). Hapus seluruh angka/email PII "
            "dan gunakan placeholder redaksi saja."
        )

    # Cek 3: Penandaan TINJAU_MANUAL saat confidence_calibrated < 0.75
    if sent_res is not None:
        conf_cal = float(sent_res.get("confidence_calibrated", 1.0))
        if conf_cal < CONFIDENCE_THRESHOLD:
            lowered = draft.lower()
            if "tinjau_manual" not in lowered and "peninjauan manual" not in lowered and "verifikasi manual" not in lowered:
                issues.append(
                    f"Confidence terkalibrasi ({conf_cal:.4f}) < {CONFIDENCE_THRESHOLD}; "
                    "jawaban wajib mencantumkan flag eksplisit `TINJAU_MANUAL` untuk verifikasi operator manusia."
                )

    # Cek 4: Kesesuaian unit & status tiket apabila needs_ticket=True
    if needs_ticket:
        if ticket is None:
            issues.append("Tiket eskalasi seharusnya dibuat namun tidak ditemukan.")
        else:
            if sent_res and ticket.get("unit_tujuan") != sent_res.get("unit_tujuan"):
                issues.append(
                    f"Unit tujuan tiket ({ticket.get('unit_tujuan')}) tidak konsisten dengan "
                    f"unit klasifikasi ({sent_res.get('unit_tujuan')})."
                )
            if ticket.get("status") != "PENDING_HUMAN_APPROVAL":
                issues.append("Status tiket awal wajib PENDING_HUMAN_APPROVAL.")
            if str(ticket.get("ticket_id", "")) not in draft:
                issues.append(
                    f"Jawaban wajib menyebut ID tiket {ticket.get('ticket_id')} beserta status "
                    "PENDING_HUMAN_APPROVAL."
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if issues and rev_count < MAX_SELF_CORRECTION_REVISIONS:
        feedback = " | ".join(issues)
        trace.append(
            f"[self_corrector] FAIL (rev {rev_count} -> {rev_count + 1}): {feedback}"
        )
        return {
            "critique_passed": False,
            "critique_feedback": feedback,
            "revision_count": rev_count + 1,
            "self_corrected": True,
            "latency_ms": _merge_latency(state, coordination_ms=elapsed_ms),
            "trace_log": trace,
        }

    # Final safety net: sensor jika ada PII pribadi tersisa setelah batas revisi
    final_text, _ = redact_pii(draft, allow_official_emails=True)
    passed = len(issues) == 0
    trace.append(
        f"[self_corrector] {'PASS' if passed else 'MAX_REV_STOP'} (revisions={rev_count})"
    )
    return {
        "critique_passed": passed,
        "critique_feedback": "" if passed else " | ".join(issues),
        "final_response": final_text,
        "citations": _extract_citations(final_text),
        "latency_ms": _merge_latency(state, coordination_ms=elapsed_ms),
        "trace_log": trace,
    }


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Node 7: Memperbarui Short-Term Memory & menulis audit ke SQLite interaction_logs."""
    t0 = time.perf_counter()
    final_text = state.get("final_response") or state.get("draft_response") or ""
    redacted_input = state.get("redacted_input") or state.get("raw_input", "")
    trace = list(state.get("trace_log") or [])

    history = list(state.get("conversation_history") or [])
    if not state.get("guardrail_blocked"):
        history.append(
            {
                "user": redacted_input,
                "assistant": final_text[:500],
            }
        )
        # Simpan maksimal 6 turn terakhir di Short-Term Memory agar konteks selalu ringkas
        history = history[-6:]

    start_ts = float(state.get("run_start_ts") or t0)
    finalize_ms = (time.perf_counter() - t0) * 1000.0
    lat = _merge_latency(state, coordination_ms=finalize_ms)
    lat["total_ms"] = round((time.perf_counter() - start_ts) * 1000.0, 3)

    tokens = dict(
        state.get("token_usage")
        or {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "llm_calls": 0,
            "actual_cost_note": "Rp 0 (Google AI Studio Free Tier)",
        }
    )

    log_interaction(
        run_id=state.get("run_id", ""),
        session_id=state.get("session_id", "default"),
        mode=state.get("mode", "auto"),
        route=state.get("route", "UNKNOWN"),
        total_latency_ms=lat["total_ms"],
        total_tokens=int(tokens.get("total_tokens", 0)),
        self_corrected=bool(state.get("self_corrected", False)),
        guardrail_triggered=bool(state.get("guardrail_blocked", False)),
    )

    trace.append(
        f"[finalize] logged run_id={state.get('run_id')} | total_ms={lat['total_ms']}ms "
        f"| total_tokens={tokens.get('total_tokens', 0)}"
    )

    return {
        "final_response": final_text,
        "conversation_history": history,
        "latency_ms": lat,
        "token_usage": tokens,
        "trace_log": trace,
    }
