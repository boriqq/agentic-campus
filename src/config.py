"""Konfigurasi terpusat path, seed, model, RAG, agen, dan artefak evaluasi."""

from pathlib import Path

# Reproducibility
SEED: int = 42

# Project Root & Directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "Dataset_UIN.csv"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
MODEL_DIR: Path = MODELS_DIR / "indobert_sentimen_v2"
EVAL_RESULTS_DIR: Path = BASE_DIR / "eval_results"

# Processed Data Artifacts
CLEAN_DATA_PATH: Path = PROCESSED_DATA_DIR / "Dataset_UIN_clean.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_PATH: Path = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"
AUDIT_LOG_PATH: Path = PROCESSED_DATA_DIR / "audit_log.json"

# Model & Calibration Artifacts
PRETRAINED_MODEL_NAME: str = "indobenchmark/indobert-base-p1"
CALIBRATION_PATH: Path = MODEL_DIR / "calibration.json"

# Evaluation Artifacts
FASE1_METRICS_PATH: Path = EVAL_RESULTS_DIR / "fase1_metrics.json"
FASE1_ERRORS_PATH: Path = EVAL_RESULTS_DIR / "fase1_errors.csv"
FASE1_PLOT_PATH: Path = EVAL_RESULTS_DIR / "fase1_calibration_cm.png"

# Label Mapping
LABELS: list[str] = ["negatif", "netral", "positif"]
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

# Training Hyperparameters (Ramah VRAM 6 GB)
MAX_LEN: int = 128
BATCH_SIZE: int = 8
GRAD_ACCUM: int = 2
EPOCHS: int = 6
LEARNING_RATE: float = 2e-5
WEIGHT_DECAY: float = 0.01
WARMUP_RATIO: float = 0.1

# Inference / Routing Threshold
CONFIDENCE_THRESHOLD: float = 0.75


# Fase 2 — Knowledge Base, Storage & RAG Paths
KB_SOP_DIR: Path = DATA_DIR / "kb_sop"
EVAL_DATA_DIR: Path = DATA_DIR / "eval"
RAG_EVAL_QUERIES_PATH: Path = EVAL_DATA_DIR / "rag_eval_queries.json"

STORAGE_DIR: Path = BASE_DIR / "storage"
HF_CACHE_DIR: Path = STORAGE_DIR / "hf_cache"
CHROMA_DB_DIR: Path = STORAGE_DIR / "chroma_db"
BM25_INDEX_PATH: Path = STORAGE_DIR / "bm25_index.pkl"

CHROMA_COLLECTION_NAIVE: str = "sop_naive"
CHROMA_COLLECTION_ADVANCED: str = "sop_advanced"

EMBEDDING_MODEL_NAME: str = "intfloat/multilingual-e5-small"
RERANKER_MODEL_NAME: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RRF_K: int = 60

# Evaluation Artifacts (Fase 2)
FASE2_METRICS_PATH: Path = EVAL_RESULTS_DIR / "fase2_rag_retrieval_metrics.json"
FASE2_DETAILS_PATH: Path = EVAL_RESULTS_DIR / "fase2_rag_retrieval_details.csv"
FASE2_PLOT_PATH: Path = EVAL_RESULTS_DIR / "fase2_rag_ablation.png"

# Fase 3 — Multi-Agent, Memory, Guardrails & LLM Config
CAMPUS_DB_PATH: Path = STORAGE_DIR / "campus_agent.db"
CHROMA_COLLECTION_EPISODIC: str = "episodic_cases"
PROCEDURAL_RULES_PATH: Path = BASE_DIR / "src" / "memory" / "procedural_rules.yaml"

DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_MIN_INTERVAL_SEC: float = 2.0
GEMINI_MAX_RETRIES: int = 5
# Tarif referensi standar Flash-Lite (USD per 1 juta token) untuk evaluasi Cost per Task
GEMINI_INPUT_COST_PER_1M_USD: float = 0.10
GEMINI_OUTPUT_COST_PER_1M_USD: float = 0.40

MEMENTO_MIN_SIMILARITY: float = 0.78
MEMENTO_TOP_K: int = 2
MAX_SELF_CORRECTION_REVISIONS: int = 1
SHORT_TERM_MEMORY_TURNS: int = 3

FASE3_SMOKE_TEST_PATH: Path = EVAL_RESULTS_DIR / "fase3_smoke_test_results.json"

# Fase 4 — Comprehensive Evaluation Artifacts & Checkpoints
EVAL_CHECKPOINTS_DIR: Path = EVAL_RESULTS_DIR / "checkpoints"
AGENT_EVAL_SCENARIOS_PATH: Path = EVAL_DATA_DIR / "agent_eval_scenarios.json"

FASE4_RAG_E2E_METRICS_PATH: Path = EVAL_RESULTS_DIR / "fase4_rag_e2e_metrics.json"
FASE4_RAG_E2E_DETAILS_PATH: Path = EVAL_RESULTS_DIR / "fase4_rag_e2e_details.csv"
FASE4_AGENT_METRICS_PATH: Path = EVAL_RESULTS_DIR / "fase4_agent_metrics.json"
FASE4_AGENT_DETAILS_PATH: Path = EVAL_RESULTS_DIR / "fase4_agent_details.csv"
FASE4_MEMENTO_ABLATION_PATH: Path = EVAL_RESULTS_DIR / "fase4_memento_ablation.json"
FASE4_ERROR_ANALYSIS_PATH: Path = EVAL_RESULTS_DIR / "fase4_error_analysis.csv"

FASE4_PLOT_FAITHFULNESS: Path = EVAL_RESULTS_DIR / "fase4_rag_faithfulness.png"
FASE4_PLOT_TCR: Path = EVAL_RESULTS_DIR / "fase4_tcr_by_category.png"
FASE4_PLOT_LATENCY: Path = EVAL_RESULTS_DIR / "fase4_latency_breakdown.png"
FASE4_PLOT_EVOLUTION: Path = EVAL_RESULTS_DIR / "fase4_evolution_benchmark.png"
FASE4_REPORT_PATH: Path = EVAL_RESULTS_DIR / "EVALUATION_REPORT.md"


def ensure_directories() -> None:
    """Memastikan seluruh direktori artefak Fase 1–4 tersedia."""
    for directory in (
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        EVAL_RESULTS_DIR,
        EVAL_CHECKPOINTS_DIR,
        KB_SOP_DIR,
        EVAL_DATA_DIR,
        STORAGE_DIR,
        CHROMA_DB_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
