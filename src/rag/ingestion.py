"""Pipeline ingestion Knowledge Base SOP UIN SGD Bandung (ChromaDB + BM25).

Pipeline Fase 2:
1. Membaca seluruh file .md dari data/kb_sop/ dan mengekstrak YAML frontmatter
   serta struktur heading `##`.
2. Membangun 2 koleksi terpisah di storage/chroma_db/ dengan model embedding
   lokal intfloat/multilingual-e5-small (prefix "passage: " + normalisasi L2):
   - sop_naive    : CharacterTextSplitter fixed-length (chunk_size=1000, chunk_overlap=0),
                    tanpa pemecahan struktur heading.
   - sop_advanced : RecursiveCharacterTextSplitter berbasis struktur paragraf/heading
                    (chunk_size=450, chunk_overlap=80) dengan metadata lengkap
                    (doc_id, unit, aspek_layanan, section, source).
3. Membangun dan menyimpan indeks sparse BM25Okapi dari chunks sop_advanced
   ke storage/bm25_index.pkl.
"""

from __future__ import annotations

import os
import pickle
import random
import re
import sys
from pathlib import Path
from typing import Any

# Pastikan root proyek ada di sys.path sebelum import src.config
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
    KB_SOP_DIR,
    SEED,
    ensure_directories,
)

# Gunakan cache HuggingFace lokal dan matikan Hub Kernels (quirk transformers 5.27)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ["USE_HUB_KERNELS"] = "0"


def _has_local_hf_snapshot(repo_id: str) -> bool:
    """Mengecek apakah snapshot model HuggingFace sudah tersedia di cache lokal."""
    folder_name = "models--" + repo_id.replace("/", "--")
    snapshots_dir = HF_CACHE_DIR / "hub" / folder_name / "snapshots"
    return snapshots_dir.exists() and any(snapshots_dir.iterdir())


def bm25_tokenize(text: str) -> list[str]:
    """Tokenisasi lowercase + regex alfanumerik yang mempertahankan istilah teknis.

    Mempertahankan istilah seperti e-knows, krs, toafl, salam, sso, servqual,
    serta menambahkan alias tanpa tanda hubung (mis. e-knows -> eknows) agar
    pencocokan query santai mahasiswa tetap akurat.
    """
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", str(text or "").lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok:
            joined = tok.replace("-", "")
            if joined and joined != tok:
                tokens.append(joined)
            for part in tok.split("-"):
                if len(part) >= 2:
                    tokens.append(part)
    return tokens


def parse_sop_markdown(file_path: Path) -> dict[str, Any]:
    """Membaca file Markdown SOP dan memisahkan YAML frontmatter serta isi dokumen."""
    import yaml

    raw_text = file_path.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, re.DOTALL)
    if not match:
        raise ValueError(f"YAML frontmatter tidak ditemukan di {file_path}")

    frontmatter = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()

    rel_source = str(file_path.relative_to(_PROJECT_ROOT).as_posix())
    metadata = {
        "doc_id": str(frontmatter.get("doc_id", file_path.stem)),
        "title": str(frontmatter.get("title", file_path.stem)),
        "unit": str(frontmatter.get("unit", "")),
        "secondary_unit": str(frontmatter.get("secondary_unit", "") or ""),
        "aspek_layanan": str(frontmatter.get("aspek_layanan", "")),
        "dimensi_servqual": str(frontmatter.get("dimensi_servqual", "")),
        "kategori": str(frontmatter.get("kategori", "")),
        "version": str(frontmatter.get("version", "1.0")),
        "source": rel_source,
    }
    return {"metadata": metadata, "body": body}


def split_markdown_by_h2(body: str, default_section: str = "Ringkasan") -> list[tuple[str, str]]:
    """Memecah isi dokumen Markdown berdasarkan heading level 2 (`## `)."""
    lines = body.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = default_section
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_lines:
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append((current_heading, content))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            # Abaikan judul utama H1 dan blockquote catatan agar tidak menduplikasi noise
            if line.startswith("# ") or line.startswith("> **Catatan:**"):
                continue
            current_lines.append(line)

    if current_lines:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((current_heading, content))

    return sections


def build_naive_chunks(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Membuat chunks fixed-length (chunk_size=1000, chunk_overlap=0) tanpa struktur heading."""
    from langchain_text_splitters import CharacterTextSplitter

    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=1000,
        chunk_overlap=0,
        keep_separator=False,
    )

    chunks: list[dict[str, Any]] = []
    for doc in documents:
        meta = doc["metadata"]
        splits = splitter.split_text(doc["body"])
        for idx, text in enumerate(splits):
            clean_text = text.strip()
            if not clean_text:
                continue
            chunk_id = f"{meta['doc_id']}__naive_{idx:03d}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": clean_text,
                    "metadata": {
                        "doc_id": meta["doc_id"],
                        "title": meta["title"],
                        "unit": meta["unit"],
                        "secondary_unit": meta["secondary_unit"],
                        "aspek_layanan": meta["aspek_layanan"],
                        "section": "fixed_window",
                        "source": meta["source"],
                        "chunk_index": idx,
                    },
                }
            )
    return chunks


def build_advanced_chunks(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Membuat chunks berbasis heading ## + RecursiveCharacterTextSplitter (450/80)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for doc in documents:
        meta = doc["metadata"]
        sections = split_markdown_by_h2(doc["body"], default_section=meta["title"])
        doc_chunk_idx = 0

        for section_title, section_body in sections:
            sub_chunks = splitter.split_text(section_body)
            for sub_text in sub_chunks:
                clean_sub = sub_text.strip()
                if not clean_sub:
                    continue
                # Sertakan hanya heading section masing-masing agar BM25 & Cross-Encoder
                # fokus pada konteks sub-prosedur tanpa kebocoran kata kunci dari judul dokumen lain
                contextual_text = f"## {section_title}\n{clean_sub}"
                chunk_id = f"{meta['doc_id']}__adv_{doc_chunk_idx:03d}"
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": contextual_text,
                        "metadata": {
                            "doc_id": meta["doc_id"],
                            "title": meta["title"],
                            "unit": meta["unit"],
                            "secondary_unit": meta["secondary_unit"],
                            "aspek_layanan": meta["aspek_layanan"],
                            "dimensi_servqual": meta["dimensi_servqual"],
                            "section": section_title,
                            "source": meta["source"],
                            "chunk_index": doc_chunk_idx,
                        },
                    }
                )
                doc_chunk_idx += 1

    return chunks


def run_ingestion() -> dict[str, Any]:
    """Menjalankan seluruh pipeline ingestion KB SOP ke ChromaDB dan BM25."""
    import chromadb
    import numpy as np
    import torch
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    ensure_directories()

    md_files = sorted(KB_SOP_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"Tidak ada file .md ditemukan di {KB_SOP_DIR}")

    documents = [parse_sop_markdown(path) for path in md_files]
    naive_chunks = build_naive_chunks(documents)
    advanced_chunks = build_advanced_chunks(documents)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_only = _has_local_hf_snapshot(EMBEDDING_MODEL_NAME)
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"

    print(
        f"[INFO] Memuat embedding model {EMBEDDING_MODEL_NAME} "
        f"(device={device}, local_files_only={local_only})..."
    )
    embedder = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=device,
        local_files_only=local_only,
    )

    def _encode_passages(chunks: list[dict[str, Any]]) -> list[list[float]]:
        # Spesifikasi resmi E5: gunakan prefix "passage: " saat indexing + L2 normalization
        prefixed = [f"passage: {c['text']}" for c in chunks]
        vecs = embedder.encode(
            prefixed,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.astype(np.float32).tolist()

    naive_embeddings = _encode_passages(naive_chunks)
    advanced_embeddings = _encode_passages(advanced_chunks)

    # Simpan ke ChromaDB (reset koleksi lama agar idempotent)
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

    for col_name in (CHROMA_COLLECTION_NAIVE, CHROMA_COLLECTION_ADVANCED):
        existing = [c.name for c in client.list_collections()]
        if col_name in existing:
            client.delete_collection(name=col_name)

    col_naive = client.create_collection(
        name=CHROMA_COLLECTION_NAIVE,
        metadata={"hnsw:space": "cosine", "description": "Naive fixed-length SOP chunks"},
    )
    col_naive.add(
        ids=[c["chunk_id"] for c in naive_chunks],
        documents=[c["text"] for c in naive_chunks],
        metadatas=[c["metadata"] for c in naive_chunks],
        embeddings=naive_embeddings,
    )

    col_advanced = client.create_collection(
        name=CHROMA_COLLECTION_ADVANCED,
        metadata={"hnsw:space": "cosine", "description": "Advanced heading-aware SOP chunks"},
    )
    col_advanced.add(
        ids=[c["chunk_id"] for c in advanced_chunks],
        documents=[c["text"] for c in advanced_chunks],
        metadatas=[c["metadata"] for c in advanced_chunks],
        embeddings=advanced_embeddings,
    )

    # Bangun dan simpan indeks Sparse BM25 dari chunks sop_advanced
    adv_texts = [c["text"] for c in advanced_chunks]
    tokenized_corpus = [bm25_tokenize(text) for text in adv_texts]
    bm25_index = BM25Okapi(tokenized_corpus)

    bm25_payload = {
        "bm25": bm25_index,
        "chunk_ids": [c["chunk_id"] for c in advanced_chunks],
        "documents": adv_texts,
        "metadatas": [c["metadata"] for c in advanced_chunks],
        "tokenized_corpus": tokenized_corpus,
    }
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25_payload, f)

    stats = {
        "num_documents": len(documents),
        "documents": [d["metadata"]["doc_id"] for d in documents],
        "naive_chunks_count": len(naive_chunks),
        "advanced_chunks_count": len(advanced_chunks),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": len(advanced_embeddings[0]) if advanced_embeddings else 0,
        "chroma_db_dir": str(CHROMA_DB_DIR),
        "bm25_index_path": str(BM25_INDEX_PATH),
        "per_document_chunks": {
            d["metadata"]["doc_id"]: {
                "naive": sum(
                    1 for c in naive_chunks if c["metadata"]["doc_id"] == d["metadata"]["doc_id"]
                ),
                "advanced": sum(
                    1 for c in advanced_chunks if c["metadata"]["doc_id"] == d["metadata"]["doc_id"]
                ),
            }
            for d in documents
        },
    }
    return stats


if __name__ == "__main__":
    summary = run_ingestion()
    print("=== RAG INGESTION SELESAI ===")
    print(f"Total dokumen SOP   : {summary['num_documents']}")
    print(f"Chunks sop_naive    : {summary['naive_chunks_count']}")
    print(f"Chunks sop_advanced : {summary['advanced_chunks_count']}")
    print(f"Embedding dim       : {summary['embedding_dim']} ({summary['embedding_model']})")
    print("Rincian chunks per dokumen (Naive vs Advanced):")
    for doc_id, counts in summary["per_document_chunks"].items():
        print(f"  - {doc_id:20s}: naive={counts['naive']:2d} | advanced={counts['advanced']:2d}")
    print(f"ChromaDB dir        : {summary['chroma_db_dir']}")
    print(f"BM25 index          : {summary['bm25_index_path']}")
