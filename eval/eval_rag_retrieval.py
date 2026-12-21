"""Benchmark Ablasi Retrieval RAG (Fase 2 — Agentic Campus NLP).

Membandingkan 4 konfigurasi retrieval pada 24 query ground-truth
(data/eval/rag_eval_queries.json):
1. Naive RAG (Fixed chunk + Dense only)
2. Hybrid RAG (Recursive chunk + Dense + BM25 RRF)
3. Advanced RAG (Hybrid RRF + Cross-Encoder Reranking)
4. Advanced RAG + Metadata Filter (Pre-Retrieval Filter unit + Hybrid RRF + Cross-Encoder)

Metrik evaluasi:
- Doc Recall@1, Doc Recall@3, Doc Recall@5
- MRR@5
- Keyword Hit Rate@3
- Rata-rata Retrieval Latency (ms) + breakdown (dense, bm25, rrf, rerank)

Artefak output:
- eval_results/fase2_rag_retrieval_metrics.json
- eval_results/fase2_rag_retrieval_details.csv
- eval_results/fase2_rag_ablation.png
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    FASE2_DETAILS_PATH,
    FASE2_METRICS_PATH,
    FASE2_PLOT_PATH,
    HF_CACHE_DIR,
    RAG_EVAL_QUERIES_PATH,
    ensure_directories,
)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ["USE_HUB_KERNELS"] = "0"

from src.rag.retriever import CampusRAGRetriever

CONFIGS: list[dict[str, Any]] = [
    {
        "config_key": "naive",
        "label": "1. Naive RAG\n(Fixed + Dense)",
        "short_label": "Naive RAG",
        "mode": "naive",
        "use_unit_filter": False,
    },
    {
        "config_key": "hybrid_rrf",
        "label": "2. Hybrid RAG\n(Recursive + RRF)",
        "short_label": "Hybrid RAG (RRF)",
        "mode": "hybrid_rrf",
        "use_unit_filter": False,
    },
    {
        "config_key": "advanced",
        "label": "3. Advanced RAG\n(RRF + Cross-Enc)",
        "short_label": "Advanced RAG",
        "mode": "advanced",
        "use_unit_filter": False,
    },
    {
        "config_key": "advanced_filtered",
        "label": "4. Advanced + Filter\n(Unit + RRF + CE)",
        "short_label": "Advanced + Unit Filter",
        "mode": "advanced",
        "use_unit_filter": True,
    },
]


def _evaluate_single_query(
    result: dict[str, Any],
    expected_doc_id: str,
    expected_keywords: list[str],
) -> dict[str, Any]:
    chunks = result["chunks"]
    doc_ids = [c["doc_id"] for c in chunks]

    recall_1 = 1.0 if (len(doc_ids) >= 1 and doc_ids[0] == expected_doc_id) else 0.0
    recall_3 = 1.0 if expected_doc_id in doc_ids[:3] else 0.0
    recall_5 = 1.0 if expected_doc_id in doc_ids[:5] else 0.0

    mrr_5 = 0.0
    first_match_rank = None
    for rank_idx, did in enumerate(doc_ids[:5], start=1):
        if did == expected_doc_id:
            mrr_5 = 1.0 / rank_idx
            first_match_rank = rank_idx
            break

    top3_text = " ".join(c["teks"] for c in chunks[:3]).lower()
    matched_kws = [kw for kw in expected_keywords if kw.lower() in top3_text]
    kw_hit_rate_3 = (
        len(matched_kws) / len(expected_keywords) if expected_keywords else 0.0
    )

    lat = result["latency_breakdown_ms"]
    return {
        "doc_recall_at_1": recall_1,
        "doc_recall_at_3": recall_3,
        "doc_recall_at_5": recall_5,
        "mrr_at_5": mrr_5,
        "first_match_rank": first_match_rank,
        "keyword_hit_rate_at_3": kw_hit_rate_3,
        "matched_keywords": matched_kws,
        "missed_keywords": [kw for kw in expected_keywords if kw not in matched_kws],
        "top1_doc_id": doc_ids[0] if doc_ids else "",
        "top1_section": chunks[0]["section"] if chunks else "",
        "top1_score": chunks[0]["score"] if chunks else 0.0,
        "top3_doc_ids": doc_ids[:3],
        "top5_doc_ids": doc_ids[:5],
        "dense_ms": lat["dense_ms"],
        "bm25_ms": lat["bm25_ms"],
        "rrf_ms": lat["rrf_ms"],
        "rerank_ms": lat["rerank_ms"],
        "total_retrieval_ms": lat["total_retrieval_ms"],
    }


def save_ablation_chart(
    summary_by_config: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Membuat grafik perbandingan metrik kualitas retrieval & breakdown latency."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), dpi=200)

    labels = [cfg["label"] for cfg in CONFIGS]
    keys = [cfg["config_key"] for cfg in CONFIGS]
    x = np.arange(len(keys))

    # Panel 1: Grouped Bar Chart Metrik Retrieval
    ax1 = axes[0]
    metric_specs = [
        ("doc_recall_at_1", "Recall@1", "#1D4ED8"),
        ("doc_recall_at_3", "Recall@3", "#2563EB"),
        ("doc_recall_at_5", "Recall@5", "#60A5FA"),
        ("mrr_at_5", "MRR@5", "#059669"),
        ("keyword_hit_rate_at_3", "KW Hit@3", "#D97706"),
    ]
    bar_w = 0.155
    offsets = np.linspace(-2 * bar_w, 2 * bar_w, len(metric_specs))

    for offset, (m_key, m_label, color) in zip(offsets, metric_specs):
        vals = [summary_by_config[k]["metrics"][m_key] for k in keys]
        bars = ax1.bar(
            x + offset,
            vals,
            width=bar_w,
            label=m_label,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
                color="#111827",
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel("Score (0.0 – 1.0)", fontsize=10)
    ax1.set_title("Retrieval Quality Metrics Across 4 RAG Configurations (24 Queries)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", ncol=5, fontsize=7.8, framealpha=0.95)

    # Panel 2: Stacked Bar Chart Latency Breakdown (ms)
    ax2 = axes[1]
    dense_vals = np.array([summary_by_config[k]["latency_ms"]["dense_ms"] for k in keys])
    bm25_vals = np.array([summary_by_config[k]["latency_ms"]["bm25_ms"] for k in keys])
    rrf_vals = np.array([summary_by_config[k]["latency_ms"]["rrf_ms"] for k in keys])
    rerank_vals = np.array([summary_by_config[k]["latency_ms"]["rerank_ms"] for k in keys])
    total_vals = np.array(
        [summary_by_config[k]["latency_ms"]["total_retrieval_ms"] for k in keys]
    )

    w2 = 0.50
    ax2.bar(x, dense_vals, width=w2, label="Dense (E5 + Chroma)", color="#2563EB")
    ax2.bar(x, bm25_vals, width=w2, bottom=dense_vals, label="Sparse (BM25)", color="#10B981")
    ax2.bar(
        x,
        rrf_vals,
        width=w2,
        bottom=dense_vals + bm25_vals,
        label="RRF Fusion",
        color="#F59E0B",
    )
    ax2.bar(
        x,
        rerank_vals,
        width=w2,
        bottom=dense_vals + bm25_vals + rrf_vals,
        label="Cross-Encoder Rerank",
        color="#DC2626",
    )

    max_lat = float(np.max(total_vals)) if len(total_vals) else 10.0
    for idx_i, tot in enumerate(total_vals):
        ax2.text(
            x[idx_i],
            tot + max_lat * 0.025,
            f"{tot:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#111827",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0.0, max_lat * 1.22)
    ax2.set_ylabel("Average Latency per Query (ms)", fontsize=10)
    ax2.set_title("Retrieval Latency Breakdown (Dense / BM25 / RRF / Rerank)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "Fase 2 RAG Ablation Study — Agentic Campus SOP UIN SGD Bandung",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def run_ablation_benchmark() -> dict[str, Any]:
    """Menjalankan benchmark 4 konfigurasi RAG pada seluruh 24 query evaluasi."""
    ensure_directories()

    with open(RAG_EVAL_QUERIES_PATH, "r", encoding="utf-8") as f:
        queries: list[dict[str, Any]] = json.load(f)

    retriever = CampusRAGRetriever.get_instance()

    # Warmup model (embedder + cross-encoder + Chroma) agar pengukuran latency akurat
    _ = retriever.retrieve("warmup jadwal layanan akademik SALAM", mode="naive", top_k=3)
    _ = retriever.retrieve("warmup jadwal layanan akademik SALAM", mode="advanced", top_k=3)

    detail_rows: list[dict[str, Any]] = []
    per_config_records: dict[str, list[dict[str, Any]]] = {
        cfg["config_key"]: [] for cfg in CONFIGS
    }

    for cfg in CONFIGS:
        ckey = cfg["config_key"]
        for item in queries:
            unit_filter = item["expected_unit"] if cfg["use_unit_filter"] else None
            res = retriever.retrieve(
                query=item["query"],
                mode=cfg["mode"],
                top_k=5,
                unit_filter=unit_filter,
                candidate_k=10,
            )
            ev = _evaluate_single_query(
                result=res,
                expected_doc_id=item["expected_doc_id"],
                expected_keywords=item["expected_keywords"],
            )
            row = {
                "config_key": ckey,
                "config_label": cfg["short_label"],
                "query_id": item["query_id"],
                "category": item["category"],
                "query": item["query"],
                "expected_doc_id": item["expected_doc_id"],
                "expected_unit": item["expected_unit"],
                "unit_filter_applied": unit_filter or "",
                "top1_doc_id": ev["top1_doc_id"],
                "top1_section": ev["top1_section"],
                "top1_score": ev["top1_score"],
                "top3_doc_ids": "|".join(ev["top3_doc_ids"]),
                "first_match_rank": ev["first_match_rank"] or 0,
                "doc_recall_at_1": ev["doc_recall_at_1"],
                "doc_recall_at_3": ev["doc_recall_at_3"],
                "doc_recall_at_5": ev["doc_recall_at_5"],
                "mrr_at_5": round(ev["mrr_at_5"], 4),
                "keyword_hit_rate_at_3": round(ev["keyword_hit_rate_at_3"], 4),
                "matched_keywords": "|".join(ev["matched_keywords"]),
                "missed_keywords": "|".join(ev["missed_keywords"]),
                "dense_ms": ev["dense_ms"],
                "bm25_ms": ev["bm25_ms"],
                "rrf_ms": ev["rrf_ms"],
                "rerank_ms": ev["rerank_ms"],
                "total_retrieval_ms": ev["total_retrieval_ms"],
            }
            detail_rows.append(row)
            per_config_records[ckey].append(row)

    details_df = pd.DataFrame(detail_rows)
    details_df.to_csv(FASE2_DETAILS_PATH, index=False, encoding="utf-8-sig")

    summary_by_config: dict[str, dict[str, Any]] = {}
    for cfg in CONFIGS:
        ckey = cfg["config_key"]
        recs = per_config_records[ckey]
        summary_by_config[ckey] = {
            "label": cfg["short_label"],
            "mode": cfg["mode"],
            "use_unit_filter": cfg["use_unit_filter"],
            "metrics": {
                "doc_recall_at_1": round(
                    float(np.mean([r["doc_recall_at_1"] for r in recs])), 4
                ),
                "doc_recall_at_3": round(
                    float(np.mean([r["doc_recall_at_3"] for r in recs])), 4
                ),
                "doc_recall_at_5": round(
                    float(np.mean([r["doc_recall_at_5"] for r in recs])), 4
                ),
                "mrr_at_5": round(float(np.mean([r["mrr_at_5"] for r in recs])), 4),
                "keyword_hit_rate_at_3": round(
                    float(np.mean([r["keyword_hit_rate_at_3"] for r in recs])), 4
                ),
            },
            "latency_ms": {
                "dense_ms": round(float(np.mean([r["dense_ms"] for r in recs])), 3),
                "bm25_ms": round(float(np.mean([r["bm25_ms"] for r in recs])), 3),
                "rrf_ms": round(float(np.mean([r["rrf_ms"] for r in recs])), 3),
                "rerank_ms": round(float(np.mean([r["rerank_ms"] for r in recs])), 3),
                "total_retrieval_ms": round(
                    float(np.mean([r["total_retrieval_ms"] for r in recs])), 3
                ),
            },
        }

    # Identifikasi contoh query yang gagal/lemah di Naive RAG namun diperbaiki Advanced RAG
    naive_map = {r["query_id"]: r for r in per_config_records["naive"]}
    adv_map = {r["query_id"]: r for r in per_config_records["advanced"]}
    adv_filt_map = {r["query_id"]: r for r in per_config_records["advanced_filtered"]}

    improved_examples: list[dict[str, Any]] = []
    for item in queries:
        qid = item["query_id"]
        rn = naive_map[qid]
        ra = adv_map[qid]
        raf = adv_filt_map[qid]

        doc_fixed = (rn["doc_recall_at_1"] < ra["doc_recall_at_1"]) or (
            rn["doc_recall_at_3"] < ra["doc_recall_at_3"]
        )
        kw_improved = (ra["keyword_hit_rate_at_3"] - rn["keyword_hit_rate_at_3"]) >= 0.2
        if doc_fixed or kw_improved:
            improved_examples.append(
                {
                    "query_id": qid,
                    "query": item["query"],
                    "expected_doc_id": item["expected_doc_id"],
                    "improvement_type": "doc_rank_fixed" if doc_fixed else "keyword_precision_improved",
                    "naive": {
                        "top1_doc_id": rn["top1_doc_id"],
                        "first_match_rank": rn["first_match_rank"],
                        "doc_recall_at_1": rn["doc_recall_at_1"],
                        "doc_recall_at_3": rn["doc_recall_at_3"],
                        "keyword_hit_rate_at_3": rn["keyword_hit_rate_at_3"],
                    },
                    "advanced": {
                        "top1_doc_id": ra["top1_doc_id"],
                        "top1_section": ra["top1_section"],
                        "first_match_rank": ra["first_match_rank"],
                        "doc_recall_at_1": ra["doc_recall_at_1"],
                        "doc_recall_at_3": ra["doc_recall_at_3"],
                        "keyword_hit_rate_at_3": ra["keyword_hit_rate_at_3"],
                    },
                    "advanced_filtered": {
                        "top1_doc_id": raf["top1_doc_id"],
                        "top1_section": raf["top1_section"],
                        "doc_recall_at_1": raf["doc_recall_at_1"],
                        "keyword_hit_rate_at_3": raf["keyword_hit_rate_at_3"],
                    },
                }
            )

    save_ablation_chart(summary_by_config, FASE2_PLOT_PATH)

    payload = {
        "num_queries": len(queries),
        "index_stats": {
            "sop_naive_chunks": retriever.col_naive.count(),
            "sop_advanced_chunks": retriever.col_advanced.count(),
            "bm25_chunks": len(retriever.bm25_chunk_ids),
        },
        "device": retriever.device,
        "configs": summary_by_config,
        "improved_by_advanced_examples": improved_examples,
    }

    with open(FASE2_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


def _print_report(payload: dict[str, Any]) -> None:
    idx = payload["index_stats"]
    print("\n" + "=" * 92)
    print("RINGKASAN BENCHMARK ABLASI RETRIEVAL RAG — FASE 2")
    print("=" * 92)
    print(
        f"Chunks Indexed : sop_naive={idx['sop_naive_chunks']} | "
        f"sop_advanced={idx['sop_advanced_chunks']} | bm25={idx['bm25_chunks']} "
        f"| Device={payload['device']} | Queries={payload['num_queries']}"
    )
    print("-" * 92)
    header = (
        f"{'Konfigurasi':26s} | {'R@1':>6s} | {'R@3':>6s} | {'R@5':>6s} | "
        f"{'MRR@5':>6s} | {'KW@3':>6s} | {'Dense':>6s} | {'BM25':>5s} | "
        f"{'RRF':>5s} | {'CE':>6s} | {'Total':>7s}"
    )
    print(header)
    print("-" * 92)
    for cfg in CONFIGS:
        c = payload["configs"][cfg["config_key"]]
        m = c["metrics"]
        l = c["latency_ms"]
        print(
            f"{c['label']:26s} | "
            f"{m['doc_recall_at_1']:6.4f} | {m['doc_recall_at_3']:6.4f} | "
            f"{m['doc_recall_at_5']:6.4f} | {m['mrr_at_5']:6.4f} | "
            f"{m['keyword_hit_rate_at_3']:6.4f} | "
            f"{l['dense_ms']:6.2f} | {l['bm25_ms']:5.2f} | {l['rrf_ms']:5.2f} | "
            f"{l['rerank_ms']:6.2f} | {l['total_retrieval_ms']:7.2f}"
        )
    print("-" * 92)
    examples = payload["improved_by_advanced_examples"]
    print(f"Contoh Query yang Diperbaiki oleh Advanced RAG ({len(examples)} kasus):")
    for ex in examples:
        print(
            f"  [{ex['query_id']}] ({ex['improvement_type']}) expected={ex['expected_doc_id']} | "
            f"Naive: top1={ex['naive']['top1_doc_id']} (rank={ex['naive']['first_match_rank']}, kw@3={ex['naive']['keyword_hit_rate_at_3']:.2f}) -> "
            f"Advanced: top1={ex['advanced']['top1_doc_id']} [{ex['advanced']['top1_section']}] "
            f"(rank={ex['advanced']['first_match_rank']}, kw@3={ex['advanced']['keyword_hit_rate_at_3']:.2f})"
        )
        print(f"       Query: {ex['query']}")
    print("=" * 92)


if __name__ == "__main__":
    results = run_ablation_benchmark()
    _print_report(results)
