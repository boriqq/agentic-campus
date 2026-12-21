"""Analytics Tool untuk Mode Admin — Batch Sentimen IndoBERT-v2 & IKM Proksi.

Memanfaatkan `SentimentAnalyzer.predict_batch()` (IndoBERT-v2 lokal terkalibrasi)
pada dataset ulasan mahasiswa (`data/processed/Dataset_UIN_clean.csv` atau CSV
unggahan admin) untuk menghasilkan ringkasan statistik, breakdown unit/aspek/SERVQUAL,
skor proksi Indeks Kepuasan Mahasiswa (IKM 0–100), dan Top-5 serta Top-10 keluhan prioritas tinggi.
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CLEAN_DATA_PATH, LABELS
from src.guardrails.security import redact_pii
from src.memory.case_memory import determine_priority_and_sla
from src.nlp.sentiment_service import SentimentAnalyzer


def _load_reviews_dataframe(df_or_csv_path: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(df_or_csv_path, pd.DataFrame):
        return df_or_csv_path.copy()

    path = Path(df_or_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset ulasan tidak ditemukan: {path}")

    # Deteksi delimiter otomatis (koma vs titik koma) untuk mendukung CSV mentah & bersih
    sample_line = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[0]
    sep = ";" if sample_line.count(";") > sample_line.count(",") else ","
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig")


def _detect_text_column(df: pd.DataFrame) -> str:
    candidates = ("teks", "text", "ulasan", "review", "komentar", "pesan")
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    # Fallback ke kolom bertipe string/object pertama
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            return str(col)
    raise ValueError(f"Tidak menemukan kolom teks pada dataset dengan kolom: {list(df.columns)}")


def _ikm_grade(score: float) -> str:
    if score >= 88.31:
        return "A (Sangat Baik)"
    if score >= 76.61:
        return "B (Baik)"
    if score >= 65.00:
        return "C (Kurang Baik)"
    return "D (Tidak Baik)"


def _build_group_breakdown(
    predictions: list[dict[str, Any]], key: str
) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "positif": 0, "netral": 0, "negatif": 0}
    )
    for pred in predictions:
        group_val = str(pred[key])
        sent = str(pred["sentimen"])
        buckets[group_val]["total"] += 1
        if sent in buckets[group_val]:
            buckets[group_val][sent] += 1

    rows: list[dict[str, Any]] = []
    for group_name, counts in buckets.items():
        tot = counts["total"]
        rows.append(
            {
                key: group_name,
                "total": tot,
                "positif": counts["positif"],
                "netral": counts["netral"],
                "negatif": counts["negatif"],
                "pct_negatif": round((counts["negatif"] / tot) * 100.0, 2) if tot else 0.0,
                "pct_positif": round((counts["positif"] / tot) * 100.0, 2) if tot else 0.0,
            }
        )
    # Urutkan dari jumlah keluhan negatif terbanyak agar prioritas perbaikan langsung terlihat
    rows.sort(key=lambda r: (-r["negatif"], -r["pct_negatif"], -r["total"]))
    return rows


def analyze_reviews_batch(
    df_or_csv_path: pd.DataFrame | str | Path = CLEAN_DATA_PATH,
    limit: int | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Menjalankan analisis sentimen batch IndoBERT-v2 & ringkasan manajerial IKM."""
    t0 = time.perf_counter()
    df = _load_reviews_dataframe(df_or_csv_path)
    text_col = _detect_text_column(df)

    df = df.dropna(subset=[text_col]).copy()
    if limit is not None and limit > 0:
        df = df.head(int(limit)).copy()

    texts = df[text_col].astype(str).str.strip().tolist()
    ids = (
        df["id"].tolist()
        if "id" in df.columns
        else list(range(1, len(texts) + 1))
    )

    if not texts:
        return {
            "total_ulasan": 0,
            "sentiment_counts": {lbl: 0 for lbl in LABELS},
            "sentiment_percentages": {lbl: 0.0 for lbl in LABELS},
            "action_counts": {"PERLU_DITINDAK": 0, "TINJAU_MANUAL": 0, "NORMAL": 0},
            "breakdown_by_unit": [],
            "breakdown_by_aspek": [],
            "breakdown_by_servqual": [],
            "avg_likert_proxy": 0.0,
            "ikm_proxy_score": 0.0,
            "ikm_grade": "N/A",
            "top_5_priority_complaints": [],
            "top_10_priority_complaints": [],
            "processing_latency_ms": 0.0,
            "avg_latency_per_review_ms": 0.0,
        }

    analyzer = SentimentAnalyzer.get_instance()
    predictions = analyzer.predict_batch(texts, batch_size=batch_size)
    total_ms = (time.perf_counter() - t0) * 1000.0

    total = len(predictions)
    sentiment_counts = {lbl: 0 for lbl in LABELS}
    action_counts = {"PERLU_DITINDAK": 0, "TINJAU_MANUAL": 0, "NORMAL": 0}
    likert_scores: list[float] = []
    negative_candidates: list[dict[str, Any]] = []

    for row_id, raw_text, pred in zip(ids, texts, predictions):
        sent = pred["sentimen"]
        sentiment_counts[sent] = sentiment_counts.get(sent, 0) + 1
        aksi = pred["rekomendasi_tindakan"]
        action_counts[aksi] = action_counts.get(aksi, 0) + 1

        # Skor Likert proksi (1..5) berbasis probabilitas terkalibrasi IndoBERT-v2
        probs = pred["probabilities"]
        likert_val = (
            1.0 * float(probs.get("negatif", 0.0))
            + 3.0 * float(probs.get("netral", 0.0))
            + 5.0 * float(probs.get("positif", 0.0))
        )
        likert_scores.append(likert_val)

        if sent == "negatif":
            safe_text, _ = redact_pii(raw_text)
            prioritas, sla_jam = determine_priority_and_sla(
                text=safe_text,
                sentimen="negatif",
                unit_tujuan=pred["unit_tujuan"],
            )
            negative_candidates.append(
                {
                    "id": row_id,
                    "teks": safe_text[:240],
                    "unit_tujuan": pred["unit_tujuan"],
                    "aspek_layanan": pred["aspek_layanan"],
                    "dimensi_servqual": pred["dimensi_servqual"],
                    "prioritas": prioritas,
                    "sla_target_jam": sla_jam,
                    "confidence_calibrated": pred["confidence_calibrated"],
                    "rekomendasi_tindakan": aksi,
                }
            )

    priority_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    negative_candidates.sort(
        key=lambda item: (
            priority_rank.get(item["prioritas"], 2),
            -float(item["confidence_calibrated"]),
        )
    )
    top_5_complaints = negative_candidates[:5]
    top_10_complaints = negative_candidates[:10]

    avg_likert = float(np.mean(likert_scores))
    # Rumus konversi IKM standar (SOP-08-SERVQUAL-IKM): (Rata-rata Likert / 5) * 100
    ikm_score = round((avg_likert / 5.0) * 100.0, 2)

    sentiment_percentages = {
        lbl: round((sentiment_counts[lbl] / total) * 100.0, 2) for lbl in LABELS
    }

    source_desc = (
        str(df_or_csv_path)
        if isinstance(df_or_csv_path, (str, Path))
        else "uploaded_dataframe"
    )

    return {
        "source": source_desc,
        "total_ulasan": total,
        "sentiment_counts": sentiment_counts,
        "sentiment_percentages": sentiment_percentages,
        "action_counts": action_counts,
        "breakdown_by_unit": _build_group_breakdown(predictions, "unit_tujuan"),
        "breakdown_by_aspek": _build_group_breakdown(predictions, "aspek_layanan"),
        "breakdown_by_servqual": _build_group_breakdown(predictions, "dimensi_servqual"),
        "avg_likert_proxy": round(avg_likert, 3),
        "ikm_proxy_score": ikm_score,
        "ikm_grade": _ikm_grade(ikm_score),
        "top_5_priority_complaints": top_5_complaints,
        "top_10_priority_complaints": top_10_complaints,
        "processing_latency_ms": round(total_ms, 2),
        "avg_latency_per_review_ms": round(total_ms / total, 3),
    }


if __name__ == "__main__":
    report = analyze_reviews_batch(CLEAN_DATA_PATH, limit=100)
    print(f"Total ulasan      : {report['total_ulasan']}")
    print(f"Sentimen (%)      : {report['sentiment_percentages']}")
    print(f"Aksi              : {report['action_counts']}")
    print(f"IKM Proksi        : {report['ikm_proxy_score']} ({report['ikm_grade']})")
    print(f"Latency           : {report['processing_latency_ms']} ms ({report['avg_latency_per_review_ms']} ms/item)")
    print("Top unit negatif  :", report["breakdown_by_unit"][:3])
    print("Top-5 complaints  :", len(report["top_5_priority_complaints"]))
