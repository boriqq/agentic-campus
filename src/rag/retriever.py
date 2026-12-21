"""Advanced RAG Retriever (Naive, Hybrid RRF, dan Cross-Encoder Reranking).

Menyediakan class `CampusRAGRetriever` (singleton) dengan 3 mode pencarian:
- mode="naive"      : Dense-only pada koleksi sop_naive (Top-K).
- mode="hybrid_rrf" : Pencarian paralel Dense (sop_advanced, Top-10) + BM25 (Top-10)
                      digabung via Reciprocal Rank Fusion (k=60), mendukung
                      Pre-Retrieval Metadata Filtering (`unit_filter`).
- mode="advanced"   : hybrid_rrf (Top-10 kandidat) + Post-Retrieval Re-ranking
                      menggunakan Cross-Encoder lokal
                      `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Top-K final, default 4).
"""

from __future__ import annotations

import os
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    BM25_INDEX_PATH,
    CHROMA_COLLECTION_ADVANCED,
    CHROMA_COLLECTION_NAIVE,
    CHROMA_DB_DIR,
    EMBEDDING_MODEL_NAME,
    HF_CACHE_DIR,
    RERANKER_MODEL_NAME,
    RRF_K,
)
from src.rag.ingestion import _has_local_hf_snapshot, bm25_tokenize

# Gunakan cache HuggingFace lokal dan matikan Hub Kernels (quirk transformers 5.27)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ["USE_HUB_KERNELS"] = "0"


class CampusRAGRetriever:
    """Singleton RAG Retriever untuk Knowledge Base SOP UIN SGD Bandung."""

    _instance: CampusRAGRetriever | None = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> CampusRAGRetriever:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        chroma_dir: Path | str = CHROMA_DB_DIR,
        bm25_path: Path | str = BM25_INDEX_PATH,
        device: str | None = None,
    ) -> None:
        if self._initialized:
            return

        with self._lock:
            if self._initialized:
                return

            import chromadb
            import torch
            from sentence_transformers import CrossEncoder, SentenceTransformer

            self.chroma_dir = Path(chroma_dir)
            self.bm25_path = Path(bm25_path)

            if not self.chroma_dir.exists():
                raise FileNotFoundError(
                    f"ChromaDB directory tidak ditemukan: {self.chroma_dir}. "
                    "Jalankan src/rag/ingestion.py terlebih dahulu."
                )
            if not self.bm25_path.exists():
                raise FileNotFoundError(
                    f"BM25 index tidak ditemukan: {self.bm25_path}. "
                    "Jalankan src/rag/ingestion.py terlebih dahulu."
                )

            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

            emb_local = _has_local_hf_snapshot(EMBEDDING_MODEL_NAME)
            rerank_local = _has_local_hf_snapshot(RERANKER_MODEL_NAME)
            if emb_local and rerank_local:
                os.environ["HF_HUB_OFFLINE"] = "1"

            self.embedder = SentenceTransformer(
                EMBEDDING_MODEL_NAME,
                device=self.device,
                local_files_only=emb_local,
            )
            self.reranker = CrossEncoder(
                RERANKER_MODEL_NAME,
                device=self.device,
                local_files_only=rerank_local,
            )

            self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self.col_naive = self.chroma_client.get_collection(CHROMA_COLLECTION_NAIVE)
            self.col_advanced = self.chroma_client.get_collection(
                CHROMA_COLLECTION_ADVANCED
            )

            with open(self.bm25_path, "rb") as f:
                bm25_data = pickle.load(f)

            self.bm25 = bm25_data["bm25"]
            self.bm25_chunk_ids: list[str] = bm25_data["chunk_ids"]
            self.bm25_documents: list[str] = bm25_data["documents"]
            self.bm25_metadatas: list[dict[str, Any]] = bm25_data["metadatas"]

            self._initialized = True

    @classmethod
    def get_instance(cls) -> CampusRAGRetriever:
        """Mengembalikan instance singleton CampusRAGRetriever."""
        return cls()

    @classmethod
    def reset_instance(cls) -> None:
        """Mereset singleton (khusus keperluan pengujian)."""
        with cls._lock:
            cls._instance = None
            cls._initialized = False

    def _encode_query(self, query: str) -> list[float]:
        """Meng-encode query menggunakan prefix resmi E5 ('query: ') + normalisasi L2."""
        vec = self.embedder.encode(
            [f"query: {str(query or '').strip()}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()

    @staticmethod
    def _matches_unit_filter(meta: dict[str, Any], unit_filter: str | None) -> bool:
        if not unit_filter:
            return True
        target = unit_filter.strip().lower()
        primary = str(meta.get("unit", "")).strip().lower()
        secondary = str(meta.get("secondary_unit", "")).strip().lower()
        return target == primary or (bool(secondary) and target == secondary)

    def _dense_search(
        self,
        collection: Any,
        query: str,
        top_k: int,
        unit_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        query_vec = self._encode_query(query)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "include": ["documents", "metadatas", "distances"],
        }

        if unit_filter:
            # Hitung jumlah kandidat terfilter agar n_results tidak melebihi jumlah tersedia
            matching_count = sum(
                1 for m in self.bm25_metadatas if self._matches_unit_filter(m, unit_filter)
            )
            if matching_count == 0:
                return [], (time.perf_counter() - t0) * 1000.0
            query_kwargs["where"] = {
                "$or": [{"unit": unit_filter}, {"secondary_unit": unit_filter}]
            }
            query_kwargs["n_results"] = min(top_k, matching_count)
        else:
            query_kwargs["n_results"] = min(top_k, collection.count())

        raw = collection.query(**query_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for rank, (cid, doc_text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            # Pada ruang cosine ChromaDB, similarity = 1 - cosine_distance
            sim_score = float(1.0 - dist)
            results.append(
                {
                    "chunk_id": cid,
                    "teks": doc_text,
                    "doc_id": str(meta.get("doc_id", "")),
                    "section": str(meta.get("section", "")),
                    "unit": str(meta.get("unit", "")),
                    "aspek_layanan": str(meta.get("aspek_layanan", "")),
                    "source": str(meta.get("source", "")),
                    "score": round(sim_score, 6),
                    "rank": rank,
                }
            )
        return results, elapsed_ms

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        unit_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        tokens = bm25_tokenize(query)
        if not tokens:
            return [], (time.perf_counter() - t0) * 1000.0

        scores = self.bm25.get_scores(tokens)
        scored_indices = [
            (idx, float(scores[idx]))
            for idx in range(len(scores))
            if scores[idx] > 0.0
            and self._matches_unit_filter(self.bm25_metadatas[idx], unit_filter)
        ]
        scored_indices.sort(key=lambda item: item[1], reverse=True)
        top_items = scored_indices[:top_k]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        results: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(top_items, start=1):
            meta = self.bm25_metadatas[idx]
            results.append(
                {
                    "chunk_id": self.bm25_chunk_ids[idx],
                    "teks": self.bm25_documents[idx],
                    "doc_id": str(meta.get("doc_id", "")),
                    "section": str(meta.get("section", "")),
                    "unit": str(meta.get("unit", "")),
                    "aspek_layanan": str(meta.get("aspek_layanan", "")),
                    "source": str(meta.get("source", "")),
                    "score": round(score, 6),
                    "rank": rank,
                }
            )
        return results, elapsed_ms

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
        rrf_k: int = RRF_K,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        rrf_scores: dict[str, float] = {}
        dense_rank_map: dict[str, int] = {}
        bm25_rank_map: dict[str, int] = {}
        item_map: dict[str, dict[str, Any]] = {}

        for item in dense_results:
            cid = item["chunk_id"]
            dense_rank_map[cid] = item["rank"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + item["rank"])
            item_map[cid] = item

        for item in bm25_results:
            cid = item["chunk_id"]
            bm25_rank_map[cid] = item["rank"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + item["rank"])
            if cid not in item_map:
                item_map[cid] = item

        sorted_cids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (
                -rrf_scores[cid],
                dense_rank_map.get(cid, 9999),
                bm25_rank_map.get(cid, 9999),
                cid,
            ),
        )

        fused: list[dict[str, Any]] = []
        for rank, cid in enumerate(sorted_cids, start=1):
            base = item_map[cid]
            fused.append(
                {
                    "chunk_id": cid,
                    "teks": base["teks"],
                    "doc_id": base["doc_id"],
                    "section": base["section"],
                    "unit": base["unit"],
                    "aspek_layanan": base["aspek_layanan"],
                    "source": base["source"],
                    "score": round(float(rrf_scores[cid]), 6),
                    "rank": rank,
                }
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return fused, elapsed_ms

    def _cross_encoder_rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        if not candidates:
            return [], 0.0

        pairs = [(query, c["teks"]) for c in candidates]
        raw_scores = self.reranker.predict(pairs, show_progress_bar=False)
        scored = [
            (cand, float(score)) for cand, score in zip(candidates, raw_scores)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        reranked: list[dict[str, Any]] = []
        for rank, (cand, score) in enumerate(scored[:top_k], start=1):
            reranked.append(
                {
                    "chunk_id": cand["chunk_id"],
                    "teks": cand["teks"],
                    "doc_id": cand["doc_id"],
                    "section": cand["section"],
                    "unit": cand["unit"],
                    "aspek_layanan": cand["aspek_layanan"],
                    "source": cand["source"],
                    "score": round(score, 6),
                    "rank": rank,
                }
            )
        return reranked, elapsed_ms

    def retrieve(
        self,
        query: str,
        mode: str = "advanced",
        top_k: int = 4,
        unit_filter: str | None = None,
        candidate_k: int = 10,
    ) -> dict[str, Any]:
        """Menjalankan pencarian dokumen SOP sesuai mode yang dipilih.

        Args:
            query: Pertanyaan pengguna.
            mode: Salah satu dari 'naive', 'hybrid_rrf', atau 'advanced'.
            top_k: Jumlah chunk final yang dikembalikan (default 4).
            unit_filter: Filter pre-retrieval berdasarkan unit penanggung jawab
                (berlaku pada mode 'hybrid_rrf' dan 'advanced').
            candidate_k: Jumlah kandidat awal per kanal untuk RRF & reranking (default 10).
        """
        valid_modes = {"naive", "hybrid_rrf", "advanced"}
        if mode not in valid_modes:
            raise ValueError(f"Mode '{mode}' tidak valid. Pilih dari {sorted(valid_modes)}.")

        total_t0 = time.perf_counter()
        dense_ms = 0.0
        bm25_ms = 0.0
        rrf_ms = 0.0
        rerank_ms = 0.0

        if mode == "naive":
            chunks, dense_ms = self._dense_search(
                collection=self.col_naive,
                query=query,
                top_k=top_k,
                unit_filter=None,
            )
        elif mode == "hybrid_rrf":
            dense_cands, dense_ms = self._dense_search(
                collection=self.col_advanced,
                query=query,
                top_k=candidate_k,
                unit_filter=unit_filter,
            )
            bm25_cands, bm25_ms = self._bm25_search(
                query=query,
                top_k=candidate_k,
                unit_filter=unit_filter,
            )
            fused, rrf_ms = self._reciprocal_rank_fusion(
                dense_cands, bm25_cands, rrf_k=RRF_K
            )
            chunks = fused[:top_k]
        else:  # mode == "advanced"
            dense_cands, dense_ms = self._dense_search(
                collection=self.col_advanced,
                query=query,
                top_k=candidate_k,
                unit_filter=unit_filter,
            )
            bm25_cands, bm25_ms = self._bm25_search(
                query=query,
                top_k=candidate_k,
                unit_filter=unit_filter,
            )
            fused, rrf_ms = self._reciprocal_rank_fusion(
                dense_cands, bm25_cands, rrf_k=RRF_K
            )
            top_candidates = fused[:candidate_k]
            chunks, rerank_ms = self._cross_encoder_rerank(
                query=query,
                candidates=top_candidates,
                top_k=top_k,
            )

        total_ms = (time.perf_counter() - total_t0) * 1000.0
        return {
            "query": query,
            "mode": mode,
            "unit_filter": unit_filter,
            "top_k": top_k,
            "chunks": chunks,
            "latency_breakdown_ms": {
                "dense_ms": round(dense_ms, 3),
                "bm25_ms": round(bm25_ms, 3),
                "rrf_ms": round(rrf_ms, 3),
                "rerank_ms": round(rerank_ms, 3),
                "total_retrieval_ms": round(total_ms, 3),
            },
        }


if __name__ == "__main__":
    retriever = CampusRAGRetriever.get_instance()
    sample_query = "Apa syarat dan alur mengurus surat bebas pustaka buat sidang skripsi?"
    for m in ("naive", "hybrid_rrf", "advanced"):
        out = retriever.retrieve(sample_query, mode=m, top_k=3)
        print(f"\n[{m.upper()}] latency={out['latency_breakdown_ms']}")
        for c in out["chunks"]:
            print(
                f"  #{c['rank']} doc={c['doc_id']} | unit={c['unit']} | "
                f"section={c['section']} | score={c['score']:.4f}"
            )
