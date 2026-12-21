"""Episodic Memory (Memento / Case-Based Reasoning), Procedural Loader, & SQLite Store.

Menyediakan:
- Inisialisasi SQLite WAL mode (`storage/campus_agent.db`) dengan 3 tabel:
  1. `tickets`
  2. `case_memory`
  3. `interaction_logs`
- Loader Procedural Memory (`src/memory/procedural_rules.yaml`) + penentuan prioritas & SLA.
- `MementoCaseMemory` (singleton): menyimpan & mengindeks `problem_description`
  ke ChromaDB koleksi `episodic_cases` menggunakan `intfloat/multilingual-e5-small`
  lokal (prefix 'passage: ' / 'query: ', L2-normalized cosine), menyediakan
  `seed_initial_cases()`, `retrieve_similar_cases()`, dan `store_case()`.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    CAMPUS_DB_PATH,
    CHROMA_COLLECTION_EPISODIC,
    CHROMA_DB_DIR,
    EMBEDDING_MODEL_NAME,
    HF_CACHE_DIR,
    MEMENTO_MIN_SIMILARITY,
    MEMENTO_TOP_K,
    PROCEDURAL_RULES_PATH,
    ensure_directories,
)
from src.rag.ingestion import _has_local_hf_snapshot

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ["USE_HUB_KERNELS"] = "0"


def utc_now_iso() -> str:
    """Mengembalikan timestamp ISO-8601 UTC saat ini."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@lru_cache(maxsize=1)
def load_procedural_rules() -> dict[str, Any]:
    """Membaca Procedural Memory baku dari src/memory/procedural_rules.yaml."""
    if not PROCEDURAL_RULES_PATH.exists():
        raise FileNotFoundError(f"Procedural rules tidak ditemukan: {PROCEDURAL_RULES_PATH}")
    with open(PROCEDURAL_RULES_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def determine_priority_and_sla(
    text: str,
    sentimen: str,
    unit_tujuan: str,
) -> tuple[str, int]:
    """Menentukan prioritas (HIGH/MEDIUM/LOW) dan SLA target jam berdasarkan Procedural Memory."""
    rules = load_procedural_rules()
    emergency_kws: list[str] = rules.get("priority_rules", {}).get("emergency_keywords", [])
    lowered = str(text or "").lower()

    has_emergency = any(
        re.search(rf"\b{re.escape(kw.lower())}\b", lowered) for kw in emergency_kws
    )

    if str(sentimen).lower() == "negatif":
        prioritas = "HIGH" if has_emergency else "MEDIUM"
    else:
        prioritas = "LOW"

    sla_matrix: dict[str, Any] = rules.get("unit_sla_matrix", {})
    default_unit = rules.get("default_unit", "BAK / Fakultas")
    unit_cfg = sla_matrix.get(unit_tujuan) or sla_matrix.get(default_unit) or {}
    sla_jam = int(unit_cfg.get(prioritas, 48))
    return prioritas, sla_jam


def get_db_connection(db_path: Path | str = CAMPUS_DB_PATH) -> sqlite3.Connection:
    """Membuka koneksi SQLite dalam mode WAL."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_database(db_path: Path | str = CAMPUS_DB_PATH) -> None:
    """Membuat 3 tabel utama (tickets, case_memory, interaction_logs) secara idempotent."""
    with get_db_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                unit_tujuan TEXT NOT NULL,
                aspek_layanan TEXT NOT NULL,
                dimensi_servqual TEXT NOT NULL,
                sentimen TEXT NOT NULL,
                confidence_calibrated REAL NOT NULL,
                prioritas TEXT NOT NULL,
                sla_target_jam INTEGER NOT NULL,
                ringkasan_masalah TEXT NOT NULL,
                rekomendasi_tindakan TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING_HUMAN_APPROVAL',
                reviewer_note TEXT DEFAULT '',
                updated_at TEXT,
                raw_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS case_memory (
                case_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                problem_description TEXT NOT NULL,
                aspek_layanan TEXT NOT NULL,
                unit_tujuan TEXT NOT NULL,
                sentimen TEXT NOT NULL,
                plan_steps_json TEXT NOT NULL,
                tools_used_json TEXT NOT NULL,
                final_outcome TEXT NOT NULL,
                lesson_learned TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interaction_logs (
                run_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                route TEXT NOT NULL,
                total_latency_ms REAL NOT NULL,
                total_tokens INTEGER NOT NULL,
                self_corrected INTEGER NOT NULL DEFAULT 0,
                guardrail_triggered INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def log_interaction(
    run_id: str,
    session_id: str,
    mode: str,
    route: str,
    total_latency_ms: float,
    total_tokens: int,
    self_corrected: bool,
    guardrail_triggered: bool,
    db_path: Path | str = CAMPUS_DB_PATH,
) -> None:
    """Mencatat satu eksekusi agen ke tabel interaction_logs untuk audit telemetri."""
    init_database(db_path)
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO interaction_logs (
                run_id, session_id, mode, route, total_latency_ms,
                total_tokens, self_corrected, guardrail_triggered, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(run_id),
                str(session_id),
                str(mode),
                str(route),
                round(float(total_latency_ms), 3),
                int(total_tokens),
                1 if self_corrected else 0,
                1 if guardrail_triggered else 0,
                utc_now_iso(),
            ),
        )
        conn.commit()


INITIAL_HISTORICAL_CASES: list[dict[str, Any]] = [
    {
        "case_id": "CASE-SEED-001",
        "problem_description": (
            "Aplikasi SALAM error terus, timeout, dan gagal simpan saat pengisian KRS "
            "menjelang deadline registrasi semester."
        ),
        "aspek_layanan": "Sistem Informasi (SALAM/Portal)",
        "unit_tujuan": "PTIPD",
        "sentimen": "negatif",
        "plan_steps": [
            "Analisis sentimen dan deteksi urgensi KRS deadline (HIGH, SLA 12 jam)",
            "Cari SOP penanganan error/timeout SALAM dan prosedur revisi KRS",
            "Buat draf tiket eskalasi PTIPD berstatus PENDING_HUMAN_APPROVAL",
        ],
        "tools_used": ["SentimentAnalyzer", "CampusRAGRetriever", "create_ticket_draft"],
        "final_outcome": (
            "PTIPD melakukan refresh sesi akun dan stabilisasi server dalam 4 jam kerja; "
            "mahasiswa berhasil menyimpan KRS tanpa duplikasi melalui mode incognito."
        ),
        "lesson_learned": (
            "Untuk keluhan SALAM error menjelang deadline KRS, selalu berikan langkah mitigasi "
            "segera (clear cache, mode incognito, hindari klik simpan ganda) sekaligus eskalasi "
            "prioritas HIGH (SLA 12 jam) ke PTIPD dengan menyertakan NIM dan screenshot error."
        ),
    },
    {
        "case_id": "CASE-SEED-002",
        "problem_description": (
            "Mata kuliah belum muncul di E-Knows setelah seminggu kuliah dan presensi daring "
            "tidak tercatat padahal mahasiswa sudah klik hadir."
        ),
        "aspek_layanan": "E-Learning (E-Knows)",
        "unit_tujuan": "PTIPD",
        "sentimen": "negatif",
        "plan_steps": [
            "Analisis keluhan LMS E-Knows dan klasifikasi unit PTIPD",
            "Cari SOP sinkronisasi kelas E-Knows dan prosedur bukti presensi 1x24 jam",
            "Buat draf tiket sinkronisasi kelas ke Divisi E-Learning PTIPD",
        ],
        "tools_used": ["SentimentAnalyzer", "CampusRAGRetriever", "create_ticket_draft"],
        "final_outcome": (
            "PTIPD menyinkronkan rombel dari KRS SALAM dalam 1 hari kerja dan dosen "
            "memperbarui presensi manual berdasarkan screenshot mahasiswa."
        ),
        "lesson_learned": (
            "Ingatkan mahasiswa mengecek status KRS Approved di SALAM, meminta enrol key ke "
            "dosen pengampu, serta mengirim screenshot presensi dalam 1x24 jam agar tidak alpa."
        ),
    },
    {
        "case_id": "CASE-SEED-003",
        "problem_description": (
            "WiFi SSO kampus sering putus di ruang baca dan gagal tersambung saat muncul "
            "3 kolom konfigurasi EAP menggunakan email student."
        ),
        "aspek_layanan": "Jaringan & Infrastruktur IT",
        "unit_tujuan": "PTIPD",
        "sentimen": "negatif",
        "plan_steps": [
            "Identifikasi kendala autentikasi WiFi SSO & gangguan Access Point",
            "Ambil SOP konfigurasi EAP PEAP dan pelaporan gangguan jaringan PTIPD",
            "Buat tiket inspeksi Access Point dengan detail gedung dan lantai",
        ],
        "tools_used": ["SentimentAnalyzer", "CampusRAGRetriever", "create_ticket_draft"],
        "final_outcome": (
            "Mahasiswa tersambung setelah mengganti Identity dari email student ke NIM "
            "murni (EAP PEAP) dan PTIPD me-restart Access Point lokasi terkait."
        ),
        "lesson_learned": (
            "Kesalahan paling umum login WiFi SSO 3 kolom adalah mengisi email lengkap pada "
            "kolom Identity; tekankan penggunaan NIM saja dan batas maksimal 2 perangkat aktif."
        ),
    },
    {
        "case_id": "CASE-SEED-004",
        "problem_description": (
            "Sertifikat hasil tes TOEFL/TOAFL dari Pusat Bahasa LC terdapat salah ketik nama "
            "padahal sangat dibutuhkan untuk syarat daftar sidang skripsi."
        ),
        "aspek_layanan": "Pusat Bahasa (LC)",
        "unit_tujuan": "Pusat Bahasa (LC)",
        "sentimen": "negatif",
        "plan_steps": [
            "Deteksi prioritas HIGH karena terkait syarat sidang skripsi",
            "Cari SOP revisi sertifikat salah ketik Pusat Bahasa (LC)",
            "Buat draf tiket eskalasi prioritas HIGH (SLA 24 jam) ke Pusat Bahasa (LC)",
        ],
        "tools_used": ["SentimentAnalyzer", "CampusRAGRetriever", "create_ticket_draft"],
        "final_outcome": (
            "UPT Pusat Bahasa mencetak ulang sertifikat perbaikan gratis dalam 2 hari kerja "
            "setelah mahasiswa menyerahkan sertifikat asli dan fotokopi KTM."
        ),
        "lesson_learned": (
            "Sertakan syarat berkas revisi (sertifikat asli + fotokopi KTM/KTP) dan tegaskan "
            "bahwa kesalahan input sistem bebas biaya tambahan dengan SLA 2-3 hari kerja."
        ),
    },
    {
        "case_id": "CASE-SEED-005",
        "problem_description": (
            "Pengurusan surat bebas pustaka tertunda karena denda keterlambatan masih muncul "
            "di sistem padahal buku sudah dikembalikan tepat waktu."
        ),
        "aspek_layanan": "Perpustakaan",
        "unit_tujuan": "UPT Perpustakaan",
        "sentimen": "negatif",
        "plan_steps": [
            "Klasifikasi keluhan layanan perpustakaan dan bebas pustaka",
            "Cari SOP sengketa denda pengembalian dan syarat bebas pustaka UPT Perpustakaan",
            "Buat draf tiket verifikasi denda ke UPT Perpustakaan",
        ],
        "tools_used": ["SentimentAnalyzer", "CampusRAGRetriever", "create_ticket_draft"],
        "final_outcome": (
            "Petugas sirkulasi menghapus denda secara manual setelah verifikasi bukti "
            "pengembalian dan menerbitkan Surat Bebas Pustaka dalam 1 hari kerja."
        ),
        "lesson_learned": (
            "Arahkan mahasiswa membawa bukti pengembalian ke petugas sirkulasi untuk koreksi "
            "denda manual sekaligus memastikan unggahan skripsi di digilib sudah disetujui."
        ),
    },
]


class MementoCaseMemory:
    """Arsitektur Episodic Memory Memento / Case-Based Reasoning (SQLite + ChromaDB)."""

    _instance: MementoCaseMemory | None = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> MementoCaseMemory:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        db_path: Path | str = CAMPUS_DB_PATH,
        chroma_dir: Path | str = CHROMA_DB_DIR,
    ) -> None:
        if self._initialized:
            return

        with self._lock:
            if self._initialized:
                return

            ensure_directories()
            self.db_path = Path(db_path)
            self.chroma_dir = Path(chroma_dir)
            init_database(self.db_path)

            # Berbagi embedder & ChromaDB client dengan CampusRAGRetriever jika sudah aktif
            # agar hemat VRAM 6 GB dan mencegah konflik koneksi ChromaDB
            self._embedder: Any = None
            self._chroma_client: Any = None
            self._init_vector_backend()

            self.collection = self._chroma_client.get_or_create_collection(
                name=CHROMA_COLLECTION_EPISODIC,
                metadata={
                    "hnsw:space": "cosine",
                    "description": "Memento CBR Episodic Case Memory (UIN SGD Bandung)",
                },
            )

            self._initialized = True

    def _init_vector_backend(self) -> None:
        from src.rag.retriever import CampusRAGRetriever

        if CampusRAGRetriever._instance is not None and CampusRAGRetriever._initialized:
            rag = CampusRAGRetriever._instance
            self._embedder = rag.embedder
            self._chroma_client = rag.chroma_client
            return

        import chromadb
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        local_only = _has_local_hf_snapshot(EMBEDDING_MODEL_NAME)
        if local_only:
            os.environ["HF_HUB_OFFLINE"] = "1"

        self._embedder = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=device,
            local_files_only=local_only,
        )
        self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))

    @classmethod
    def get_instance(cls) -> MementoCaseMemory:
        """Mengembalikan instance singleton MementoCaseMemory."""
        return cls()

    @classmethod
    def reset_instance(cls) -> None:
        """Mereset singleton (khusus keperluan pengujian)."""
        with cls._lock:
            cls._instance = None
            cls._initialized = False

    def _encode_text(self, text: str, prefix: str) -> list[float]:
        vec = self._embedder.encode(
            [f"{prefix}{str(text or '').strip()}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()

    def store_case(self, case_entry: dict[str, Any]) -> str:
        """Menyimpan satu pengalaman kasus ke SQLite `case_memory` dan ChromaDB `episodic_cases`."""
        case_id = str(case_entry.get("case_id") or f"CASE-{uuid.uuid4().hex[:8].upper()}")
        created_at = str(case_entry.get("created_at") or utc_now_iso())
        problem_description = str(case_entry["problem_description"]).strip()
        aspek_layanan = str(case_entry.get("aspek_layanan", "Umum"))
        unit_tujuan = str(case_entry.get("unit_tujuan", "BAK / Fakultas"))
        sentimen = str(case_entry.get("sentimen", "negatif"))

        plan_steps = case_entry.get("plan_steps", [])
        tools_used = case_entry.get("tools_used", [])
        plan_steps_json = (
            plan_steps
            if isinstance(plan_steps, str)
            else json.dumps(plan_steps, ensure_ascii=False)
        )
        tools_used_json = (
            tools_used
            if isinstance(tools_used, str)
            else json.dumps(tools_used, ensure_ascii=False)
        )

        final_outcome = str(case_entry.get("final_outcome", "")).strip()
        lesson_learned = str(case_entry.get("lesson_learned", "")).strip()

        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO case_memory (
                    case_id, created_at, problem_description, aspek_layanan,
                    unit_tujuan, sentimen, plan_steps_json, tools_used_json,
                    final_outcome, lesson_learned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    created_at,
                    problem_description,
                    aspek_layanan,
                    unit_tujuan,
                    sentimen,
                    plan_steps_json,
                    tools_used_json,
                    final_outcome,
                    lesson_learned,
                ),
            )
            conn.commit()

        # Indeks juga ke ChromaDB episodic_cases dengan prefix resmi E5 ("passage: ")
        embedding = self._encode_text(problem_description, prefix="passage: ")
        self.collection.upsert(
            ids=[case_id],
            documents=[problem_description],
            embeddings=[embedding],
            metadatas=[
                {
                    "case_id": case_id,
                    "aspek_layanan": aspek_layanan,
                    "unit_tujuan": unit_tujuan,
                    "sentimen": sentimen,
                    "created_at": created_at,
                }
            ],
        )
        return case_id

    def seed_initial_cases(self) -> int:
        """Mengisi 5 contoh kasus historis layanan akademik secara idempotent."""
        inserted = 0
        with get_db_connection(self.db_path) as conn:
            existing_ids = {
                row["case_id"]
                for row in conn.execute("SELECT case_id FROM case_memory").fetchall()
            }

        existing_chroma_ids = set(self.collection.get().get("ids", []))

        for case in INITIAL_HISTORICAL_CASES:
            cid = case["case_id"]
            if cid not in existing_ids or cid not in existing_chroma_ids:
                self.store_case(case)
                inserted += 1
        return inserted

    def retrieve_similar_cases(
        self,
        query: str,
        top_k: int = MEMENTO_TOP_K,
        min_similarity: float = MEMENTO_MIN_SIMILARITY,
        unit_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Mencari pengalaman kasus lampau yang paling mirip dari `episodic_cases`."""
        total = self.collection.count()
        if total == 0 or not str(query or "").strip():
            return []

        q_vec = self._encode_text(query, prefix="query: ")
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [q_vec],
            "include": ["documents", "metadatas", "distances"],
        }
        if unit_filter:
            all_meta = self.collection.get(include=["metadatas"]).get("metadatas") or []
            matching = sum(
                1
                for m in all_meta
                if str((m or {}).get("unit_tujuan", "")).strip().lower()
                == unit_filter.strip().lower()
            )
            if matching == 0:
                return []
            query_kwargs["where"] = {"unit_tujuan": unit_filter}
            query_kwargs["n_results"] = min(top_k, matching)
        else:
            query_kwargs["n_results"] = min(top_k, total)

        raw = self.collection.query(**query_kwargs)

        ids = raw.get("ids", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        matched_ids_scores: list[tuple[str, float]] = []
        for cid, dist in zip(ids, dists):
            sim = float(1.0 - dist)
            if sim >= min_similarity:
                matched_ids_scores.append((cid, sim))

        if not matched_ids_scores:
            return []

        placeholders = ",".join("?" for _ in matched_ids_scores)
        id_list = [cid for cid, _ in matched_ids_scores]
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM case_memory WHERE case_id IN ({placeholders})",
                id_list,
            ).fetchall()
        row_map = {row["case_id"]: dict(row) for row in rows}

        results: list[dict[str, Any]] = []
        for cid, sim in matched_ids_scores:
            rec = row_map.get(cid)
            if not rec:
                continue
            results.append(
                {
                    "case_id": rec["case_id"],
                    "created_at": rec["created_at"],
                    "problem_description": rec["problem_description"],
                    "aspek_layanan": rec["aspek_layanan"],
                    "unit_tujuan": rec["unit_tujuan"],
                    "sentimen": rec["sentimen"],
                    "plan_steps": json.loads(rec["plan_steps_json"]),
                    "tools_used": json.loads(rec["tools_used_json"]),
                    "final_outcome": rec["final_outcome"],
                    "lesson_learned": rec["lesson_learned"],
                    "similarity": round(sim, 4),
                }
            )
        return results

    def count_cases(self) -> tuple[int, int]:
        """Mengembalikan (jumlah di SQLite, jumlah di ChromaDB episodic_cases)."""
        with get_db_connection(self.db_path) as conn:
            sql_count = int(
                conn.execute("SELECT COUNT(*) FROM case_memory").fetchone()[0]
            )
        chroma_count = int(self.collection.count())
        return sql_count, chroma_count

    def list_cases(self) -> list[dict[str, Any]]:
        """Mengembalikan seluruh kasus historis Memento dari SQLite (terbaru terlebih dahulu)."""
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM case_memory ORDER BY created_at DESC, case_id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def reset_to_seed_state(self) -> dict[str, int]:
        """Membersihkan tiket, log, & kasus non-seed lalu memulihkan 5 kasus seed awal demo."""
        with get_db_connection(self.db_path) as conn:
            del_tickets = int(conn.execute("DELETE FROM tickets").rowcount or 0)
            del_logs = int(conn.execute("DELETE FROM interaction_logs").rowcount or 0)
            del_cases = int(
                conn.execute(
                    "DELETE FROM case_memory WHERE case_id NOT LIKE ?", ("CASE-SEED-%",)
                ).rowcount
                or 0
            )
            conn.commit()

        existing_chroma_ids = list(self.collection.get().get("ids") or [])
        non_seed_ids = [cid for cid in existing_chroma_ids if not cid.startswith("CASE-SEED-")]
        if non_seed_ids:
            self.collection.delete(ids=non_seed_ids)

        seeded_now = self.seed_initial_cases()
        sql_c, chr_c = self.count_cases()
        return {
            "deleted_tickets": del_tickets,
            "deleted_logs": del_logs,
            "deleted_non_seed_cases": del_cases,
            "reseeded_cases": seeded_now,
            "sqlite_cases": sql_c,
            "chroma_cases": chr_c,
        }


if __name__ == "__main__":
    mem = MementoCaseMemory.get_instance()
    seeded = mem.seed_initial_cases()
    sql_c, chr_c = mem.count_cases()
    print(f"[INFO] Seeded={seeded} | SQLite cases={sql_c} | Chroma episodic_cases={chr_c}")

    hits = mem.retrieve_similar_cases(
        "aplikasi SALAM error terus pas isi KRS padahal besok deadline"
    )
    print(f"[TEST] Retrieved {len(hits)} similar cases:")
    for h in hits:
        print(f"  - {h['case_id']} (sim={h['similarity']}) | unit={h['unit_tujuan']} | {h['lesson_learned'][:90]}...")
    assert len(hits) >= 1 and hits[0]["case_id"] == "CASE-SEED-001"
    print("[PASS] MementoCaseMemory unit test lulus!")
