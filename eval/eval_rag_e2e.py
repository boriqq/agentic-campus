"""Benchmark End-to-End RAG: Naive RAG vs Advanced RAG (Faithfulness & Relevancy).

Menguji 10 query representatif dari data/eval/rag_eval_queries.json (mencakup
seluruh 8 dokumen SOP, termasuk Q06 dan Q15):
- Mode A: Naive RAG (`mode="naive"`, Top-3)
- Mode B: Advanced RAG (`mode="advanced"`, Top-4)

Setiap jawaban dievaluasi menggunakan LLM-as-a-Judge (Pydantic v2 terstruktur) pada:
- faithfulness_score (0-10)
- relevancy_score (0-10)
- hallucination_detected (bool)
- explanation (str)

Mendukung checkpointing/resume otomatis via `eval_results/checkpoints/fase4_rag_e2e.jsonl`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    EVAL_CHECKPOINTS_DIR,
    FASE4_RAG_E2E_DETAILS_PATH,
    FASE4_RAG_E2E_METRICS_PATH,
    HF_CACHE_DIR,
    RAG_EVAL_QUERIES_PATH,
    ensure_directories,
)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ["USE_HUB_KERNELS"] = "0"

from src.llm.gemini_client import GeminiClient
from src.rag.retriever import CampusRAGRetriever

# 10 query representatif mencakup seluruh 8 SOP (termasuk Q06 dan Q15)
SELECTED_QUERY_IDS: list[str] = [
    "Q01",  # SOP-01-SALAM
    "Q06",  # SOP-02-EKNOWS (diwajibkan)
    "Q07",  # SOP-03-WIFI-SSO
    "Q10",  # SOP-04-LC
    "Q13",  # SOP-05-PERPUS
    "Q15",  # SOP-05-PERPUS (diwajibkan)
    "Q16",  # SOP-06-BAK
    "Q17",  # SOP-06-BAK
    "Q19",  # SOP-07-PENGADUAN-SLA
    "Q22",  # SOP-08-SERVQUAL-IKM
]

CHECKPOINT_FILE: Path = EVAL_CHECKPOINTS_DIR / "fase4_rag_e2e.jsonl"


class RagJudgeOutput(BaseModel):
    """Skema Pydantic v2 hasil evaluasi LLM-as-a-Judge untuk jawaban RAG."""

    faithfulness_score: float = Field(..., ge=0.0, le=10.0)
    relevancy_score: float = Field(..., ge=0.0, le=10.0)
    hallucination_detected: bool
    explanation: str = Field(..., min_length=5)


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = f"{rec['query_id']}__{rec['rag_mode']}"
            cache[key] = rec
    return cache


def _append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _generate_rag_answer(
    client: GeminiClient,
    query: str,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    context_blocks = [
        f"[{c['doc_id']} | {c['section']}]\n{c['teks']}" for c in chunks
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Anda adalah asisten informasi SOP layanan akademik UIN Sunan Gunung Djati Bandung. "
        "Jawab pertanyaan mahasiswa HANYA berdasarkan potongan konteks SOP yang diberikan. "
        "Jangan menambahkan aturan, angka, atau prosedur yang tidak tercantum pada konteks. "
        "Sertakan sitasi [doc_id | section] secara eksplisit. Jika informasi tidak tersedia "
        "dalam konteks, nyatakan dengan jujur."
    )
    user_prompt = (
        f"Pertanyaan:\n{query}\n\n"
        f"Konteks SOP:\n{context_str}\n\n"
        "Berikan jawaban yang jelas, ringkas, dan akurat dalam Bahasa Indonesia."
    )
    return client.generate_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
        max_output_tokens=700,
    )


def _judge_rag_answer(
    client: GeminiClient,
    query: str,
    chunks: list[dict[str, Any]],
    answer: str,
) -> dict[str, Any]:
    context_blocks = [
        f"[{c['doc_id']} | {c['section']}]\n{c['teks']}" for c in chunks
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Anda adalah penilai objektif (LLM-as-a-Judge) untuk sistem RAG akademik.\n"
        "Evaluasi jawaban berdasarkan 2 metrik ketat (skala 0 sampai 10):\n"
        "1. faithfulness_score (0-10): 10 jika seluruh klaim faktual pada jawaban 100% "
        "didukung oleh Konteks SOP tanpa fabrikasi/halusinasi. Turunkan skor secara ketat "
        "jika ada klaim, angka, atau prosedur yang tidak ada di konteks.\n"
        "2. relevancy_score (0-10): 10 jika jawaban langsung menjawab seluruh inti pertanyaan "
        "pengguna secara lengkap, jelas, dan tepat sasaran. Turunkan skor jika ada sub-pertanyaan "
        "yang terlewat atau dijawab tidak sesuai konteks.\n"
        "3. hallucination_detected (bool): true jika ada klaim yang tidak didukung konteks.\n"
        "4. explanation: penjelasan singkat 1-2 kalimat dalam Bahasa Indonesia."
    )
    user_prompt = (
        f"Pertanyaan Pengguna:\n{query}\n\n"
        f"Konteks SOP yang Diberikan ke Model:\n{context_str}\n\n"
        f"Jawaban Model:\n{answer}\n\n"
        "Kembalikan penilaian dalam format JSON sesuai skema RagJudgeOutput."
    )
    return client.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_model=RagJudgeOutput,
        temperature=0.1,
        max_output_tokens=400,
    )


def run_rag_e2e_benchmark() -> dict[str, Any]:
    ensure_directories()

    with open(RAG_EVAL_QUERIES_PATH, "r", encoding="utf-8") as f:
        all_queries = {q["query_id"]: q for q in json.load(f)}

    selected_queries = [all_queries[qid] for qid in SELECTED_QUERY_IDS]
    retriever = CampusRAGRetriever.get_instance()
    client = GeminiClient.get_instance()
    client.configure_rate_limit(min_interval_sec=2.0, max_retries=5)

    # Warm-up lokal model sebelum timing
    _ = retriever.retrieve("warmup jadwal layanan SALAM", mode="naive", top_k=3)
    _ = retriever.retrieve("warmup jadwal layanan SALAM", mode="advanced", top_k=4)

    done_cache = _load_checkpoint(CHECKPOINT_FILE)
    print(
        f"[INFO] Loaded {len(done_cache)} cached items from {CHECKPOINT_FILE.name} "
        f"(target: {len(selected_queries) * 2} items)"
    )

    mode_specs = [
        {"rag_mode": "naive", "label": "Naive RAG (Top-3)", "top_k": 3},
        {"rag_mode": "advanced", "label": "Advanced RAG (Top-4)", "top_k": 4},
    ]

    records: list[dict[str, Any]] = []
    for q in selected_queries:
        qid = q["query_id"]
        for spec in mode_specs:
            rmode = spec["rag_mode"]
            key = f"{qid}__{rmode}"
            if key in done_cache:
                records.append(done_cache[key])
                print(f"  [RESUME] {key} sudah ada di checkpoint.")
                continue

            print(f"  [RUN] {qid} ({q['expected_doc_id']}) | mode={rmode} (top_k={spec['top_k']})...")
            ret = retriever.retrieve(query=q["query"], mode=rmode, top_k=spec["top_k"])
            chunks = ret["chunks"]
            context_chars = sum(len(c["teks"]) for c in chunks)
            retrieved_docs = [c["doc_id"] for c in chunks]
            top1_correct = 1 if (retrieved_docs and retrieved_docs[0] == q["expected_doc_id"]) else 0
            expected_in_ctx = 1 if q["expected_doc_id"] in retrieved_docs else 0

            gen_resp = _generate_rag_answer(client, q["query"], chunks)
            judge_resp = _judge_rag_answer(client, q["query"], chunks, gen_resp["text"])
            jdata: RagJudgeOutput = judge_resp["data"]

            rec: dict[str, Any] = {
                "query_id": qid,
                "category": q["category"],
                "expected_doc_id": q["expected_doc_id"],
                "query": q["query"],
                "rag_mode": rmode,
                "mode_label": spec["label"],
                "top_k": spec["top_k"],
                "context_chars": context_chars,
                "retrieved_doc_ids": "|".join(retrieved_docs),
                "top1_doc_match": top1_correct,
                "expected_doc_in_context": expected_in_ctx,
                "retrieval_ms": ret["latency_breakdown_ms"]["total_retrieval_ms"],
                "generation_ms": gen_resp["latency_ms"],
                "generation_tokens": gen_resp["total_tokens"],
                "judge_tokens": judge_resp["total_tokens"],
                "faithfulness_score": round(float(jdata.faithfulness_score), 2),
                "relevancy_score": round(float(jdata.relevancy_score), 2),
                "hallucination_detected": bool(jdata.hallucination_detected),
                "judge_explanation": jdata.explanation.strip(),
                "answer_preview": gen_resp["text"][:300],
            }
            _append_checkpoint(CHECKPOINT_FILE, rec)
            done_cache[key] = rec
            records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(FASE4_RAG_E2E_DETAILS_PATH, index=False, encoding="utf-8-sig")

    summary_by_mode: dict[str, Any] = {}
    for spec in mode_specs:
        rmode = spec["rag_mode"]
        sub = [r for r in records if r["rag_mode"] == rmode]
        summary_by_mode[rmode] = {
            "label": spec["label"],
            "top_k": spec["top_k"],
            "num_queries": len(sub),
            "avg_faithfulness": round(float(np.mean([r["faithfulness_score"] for r in sub])), 3),
            "avg_relevancy": round(float(np.mean([r["relevancy_score"] for r in sub])), 3),
            "hallucination_count": int(sum(1 for r in sub if r["hallucination_detected"])),
            "hallucination_rate_pct": round(
                (sum(1 for r in sub if r["hallucination_detected"]) / len(sub)) * 100.0, 2
            ),
            "top1_doc_accuracy_pct": round(
                (sum(r["top1_doc_match"] for r in sub) / len(sub)) * 100.0, 2
            ),
            "avg_context_chars": round(float(np.mean([r["context_chars"] for r in sub])), 1),
            "avg_retrieval_ms": round(float(np.mean([r["retrieval_ms"] for r in sub])), 2),
            "avg_generation_ms": round(float(np.mean([r["generation_ms"] for r in sub])), 2),
            "avg_generation_tokens": round(
                float(np.mean([r["generation_tokens"] for r in sub])), 1
            ),
        }

    payload = {
        "selected_query_ids": SELECTED_QUERY_IDS,
        "num_queries": len(selected_queries),
        "modes": summary_by_mode,
        "details_csv": str(FASE4_RAG_E2E_DETAILS_PATH.relative_to(_PROJECT_ROOT).as_posix()),
    }
    with open(FASE4_RAG_E2E_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    print("\n" + "=" * 92)
    print("RINGKASAN BENCHMARK END-TO-END RAG: NAIVE vs ADVANCED (10 QUERIES)")
    print("=" * 92)
    print(
        f"{'Mode':24s} | {'Faithful':>8s} | {'Relevan':>8s} | {'Halluc':>7s} | "
        f"{'Top1%':>6s} | {'CtxChars':>8s} | {'Ret(ms)':>8s} | {'GenTok':>7s}"
    )
    print("-" * 92)
    for mkey in ("naive", "advanced"):
        m = payload["modes"][mkey]
        print(
            f"{m['label']:24s} | {m['avg_faithfulness']:8.2f} | {m['avg_relevancy']:8.2f} | "
            f"{m['hallucination_count']:>2d}/10   | {m['top1_doc_accuracy_pct']:5.1f}% | "
            f"{m['avg_context_chars']:8.1f} | {m['avg_retrieval_ms']:8.2f} | "
            f"{m['avg_generation_tokens']:7.1f}"
        )
    print("=" * 92)


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_rag_e2e_benchmark()
    _print_summary(res)
    print(f"[DONE] Selesai dalam {time.perf_counter() - t0:.1f} detik.")
