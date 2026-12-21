"""Tool Tiket Eskalasi Terstruktur (Pydantic v2 + SQLite + Human-in-the-Loop + Memento Sync).

Menyediakan:
- Skema Pydantic v2 `EscalationTicket`.
- `create_ticket_draft(...)`: membuat & menyimpan tiket berstatus `PENDING_HUMAN_APPROVAL`
  dengan penentuan prioritas & SLA otomatis dari Procedural Memory.
- `approve_ticket(ticket_id, reviewer_note="")`: mengubah status ke `APPROVED`
  dan otomatis menyimpan pengalaman kasus ke `MementoCaseMemory` (SQLite + ChromaDB).
- `reject_ticket(ticket_id, reason="")`: mengubah status ke `REJECTED`.
- `list_tickets(status=None)`: daftar tiket untuk antrean verifikasi admin.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CAMPUS_DB_PATH
from src.guardrails.security import redact_pii
from src.memory.case_memory import (
    MementoCaseMemory,
    determine_priority_and_sla,
    get_db_connection,
    init_database,
    load_procedural_rules,
    utc_now_iso,
)


class EscalationTicket(BaseModel):
    """Skema Pydantic v2 tiket eskalasi layanan akademik UIN SGD Bandung."""

    ticket_id: str = Field(..., description="ID unik tiket eskalasi")
    session_id: str = Field(..., description="ID sesi percakapan")
    created_at: str = Field(..., description="Timestamp ISO-8601 UTC")
    unit_tujuan: str = Field(..., description="Unit penanggung jawab sesuai routing SOP")
    aspek_layanan: str = Field(..., description="Aspek layanan akademik terklasifikasi")
    dimensi_servqual: str = Field(..., description="Dimensi SERVQUAL dominan")
    sentimen: Literal["negatif", "netral", "positif"]
    confidence_calibrated: float = Field(..., ge=0.0, le=1.0)
    prioritas: Literal["HIGH", "MEDIUM", "LOW"]
    sla_target_jam: int = Field(..., gt=0)
    ringkasan_masalah: str = Field(..., min_length=3)
    rekomendasi_tindakan: Literal["TINJAU_MANUAL", "PERLU_DITINDAK", "NORMAL"]
    status: Literal["PENDING_HUMAN_APPROVAL", "APPROVED", "REJECTED"] = (
        "PENDING_HUMAN_APPROVAL"
    )


def create_ticket_draft(
    session_id: str,
    unit_tujuan: str,
    aspek_layanan: str,
    dimensi_servqual: str,
    sentimen: str,
    confidence_calibrated: float,
    ringkasan_masalah: str,
    rekomendasi_tindakan: str | None = None,
    raw_problem_text: str | None = None,
    db_path: Path | str = CAMPUS_DB_PATH,
) -> EscalationTicket:
    """Membentuk draf tiket JSON tervalidasi Pydantic dan menyimpannya ke SQLite."""
    init_database(db_path)
    rules = load_procedural_rules()

    # Pastikan ringkasan masalah bebas PII mentah sebelum disimpan
    safe_summary, _ = redact_pii(ringkasan_masalah)
    text_for_priority = raw_problem_text if raw_problem_text is not None else safe_summary

    prioritas, sla_jam = determine_priority_and_sla(
        text=text_for_priority,
        sentimen=sentimen,
        unit_tujuan=unit_tujuan,
    )

    manual_thresh = float(
        rules.get("sentiment_thresholds", {}).get("manual_review_threshold", 0.75)
    )
    if rekomendasi_tindakan is None:
        if confidence_calibrated < manual_thresh:
            rekomendasi_tindakan = "TINJAU_MANUAL"
        elif sentimen == "negatif":
            rekomendasi_tindakan = "PERLU_DITINDAK"
        else:
            rekomendasi_tindakan = "NORMAL"

    default_status = str(
        rules.get("governance", {}).get("default_ticket_status", "PENDING_HUMAN_APPROVAL")
    )

    ticket = EscalationTicket(
        ticket_id=f"TKT-{uuid.uuid4().hex[:8].upper()}",
        session_id=str(session_id),
        created_at=utc_now_iso(),
        unit_tujuan=str(unit_tujuan),
        aspek_layanan=str(aspek_layanan),
        dimensi_servqual=str(dimensi_servqual),
        sentimen=sentimen,  # type: ignore[arg-type]
        confidence_calibrated=round(float(confidence_calibrated), 4),
        prioritas=prioritas,  # type: ignore[arg-type]
        sla_target_jam=int(sla_jam),
        ringkasan_masalah=safe_summary.strip(),
        rekomendasi_tindakan=rekomendasi_tindakan,  # type: ignore[arg-type]
        status=default_status,  # type: ignore[arg-type]
    )

    raw_json = ticket.model_dump_json()
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, session_id, created_at, unit_tujuan, aspek_layanan,
                dimensi_servqual, sentimen, confidence_calibrated, prioritas,
                sla_target_jam, ringkasan_masalah, rekomendasi_tindakan,
                status, reviewer_note, updated_at, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket.ticket_id,
                ticket.session_id,
                ticket.created_at,
                ticket.unit_tujuan,
                ticket.aspek_layanan,
                ticket.dimensi_servqual,
                ticket.sentimen,
                ticket.confidence_calibrated,
                ticket.prioritas,
                ticket.sla_target_jam,
                ticket.ringkasan_masalah,
                ticket.rekomendasi_tindakan,
                ticket.status,
                "",
                ticket.created_at,
                raw_json,
            ),
        )
        conn.commit()

    return ticket


def get_ticket(
    ticket_id: str, db_path: Path | str = CAMPUS_DB_PATH
) -> dict[str, Any] | None:
    """Mengambil satu tiket berdasarkan ticket_id."""
    init_database(db_path)
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
    return dict(row) if row else None


def list_tickets(
    status: str | None = None, db_path: Path | str = CAMPUS_DB_PATH
) -> list[dict[str, Any]]:
    """Menampilkan daftar tiket eskalasi (opsional filter berdasarkan status)."""
    init_database(db_path)
    with get_db_connection(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tickets ORDER BY created_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def approve_ticket(
    ticket_id: str,
    reviewer_note: str = "",
    db_path: Path | str = CAMPUS_DB_PATH,
) -> dict[str, Any]:
    """Menyetujui tiket (HITL) dan otomatis menulis pengalaman kasus ke MementoCaseMemory."""
    init_database(db_path)
    ticket_row = get_ticket(ticket_id, db_path=db_path)
    if not ticket_row:
        raise ValueError(f"Tiket tidak ditemukan: {ticket_id}")

    now_iso = utc_now_iso()
    payload = json.loads(ticket_row["raw_json"])
    payload["status"] = "APPROVED"
    updated_json = json.dumps(payload, ensure_ascii=False)

    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE tickets
            SET status = 'APPROVED', reviewer_note = ?, updated_at = ?, raw_json = ?
            WHERE ticket_id = ?
            """,
            (reviewer_note.strip(), now_iso, updated_json, ticket_id),
        )
        conn.commit()

    # Otomatis simpan pengalaman kasus terverifikasi ke Episodic Memory (Memento CBR)
    memory = MementoCaseMemory.get_instance()
    note_text = reviewer_note.strip() or (
        f"Tiket {ticket_id} disetujui operator manusia untuk eskalasi ke "
        f"{ticket_row['unit_tujuan']} dengan target SLA {ticket_row['sla_target_jam']} jam kerja."
    )
    case_id = memory.store_case(
        {
            "case_id": f"CASE-{ticket_id}",
            "problem_description": ticket_row["ringkasan_masalah"],
            "aspek_layanan": ticket_row["aspek_layanan"],
            "unit_tujuan": ticket_row["unit_tujuan"],
            "sentimen": ticket_row["sentimen"],
            "plan_steps": [
                f"Klasifikasi sentimen ({ticket_row['sentimen']}, conf={ticket_row['confidence_calibrated']})",
                f"Prioritas {ticket_row['prioritas']} dan SLA {ticket_row['sla_target_jam']} jam ke {ticket_row['unit_tujuan']}",
                "Verifikasi Human-in-the-Loop (APPROVED)",
            ],
            "tools_used": [
                "SentimentAnalyzer",
                "CampusRAGRetriever",
                "create_ticket_draft",
                "approve_ticket",
            ],
            "final_outcome": f"APPROVED — {note_text}",
            "lesson_learned": (
                f"Kasus {ticket_row['aspek_layanan']} ({ticket_row['dimensi_servqual']}) "
                f"terverifikasi cocok dieskalasikan ke {ticket_row['unit_tujuan']} "
                f"dengan prioritas {ticket_row['prioritas']} (SLA {ticket_row['sla_target_jam']} jam). "
                f"Catatan reviewer: {note_text}"
            ),
        }
    )

    updated_ticket = get_ticket(ticket_id, db_path=db_path)
    return {
        "ticket": updated_ticket,
        "memento_case_id": case_id,
    }


def reject_ticket(
    ticket_id: str,
    reason: str = "",
    db_path: Path | str = CAMPUS_DB_PATH,
) -> dict[str, Any]:
    """Menolak draf tiket eskalasi dengan catatan alasan reviewer."""
    init_database(db_path)
    ticket_row = get_ticket(ticket_id, db_path=db_path)
    if not ticket_row:
        raise ValueError(f"Tiket tidak ditemukan: {ticket_id}")

    now_iso = utc_now_iso()
    payload = json.loads(ticket_row["raw_json"])
    payload["status"] = "REJECTED"
    updated_json = json.dumps(payload, ensure_ascii=False)

    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE tickets
            SET status = 'REJECTED', reviewer_note = ?, updated_at = ?, raw_json = ?
            WHERE ticket_id = ?
            """,
            (reason.strip(), now_iso, updated_json, ticket_id),
        )
        conn.commit()

    return get_ticket(ticket_id, db_path=db_path) or {}
