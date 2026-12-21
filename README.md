# Agentic

Proyek UAS mata kuliah Natural Language Processing (CPMK0503) untuk layanan akademik dan analitik pengaduan mahasiswa di UIN Sunan Gunung Djati Bandung.

Sistem ini menggabungkan model klasifikasi sentimen lokal (IndoBERT-v2 terkalibrasi), pencarian SOP berbasis Hybrid RAG, memori kasus Memento (Case-Based Reasoning), serta orkestrasi multi-agent LangGraph. Antarmuka utamanya berupa web app FastAPI + React, dengan fallback opsional di Streamlit.

## Gambaran Arsitektur

| Bagian | Implementasi |
| :--- | :--- |
| Klasifikasi & Kalibrasi | Fine-tuning `indobenchmark/indobert-base-p1` lokal pada 510 ulasan bersih (`zero overlap`), diikuti Temperature Scaling (`scipy.optimize`) pada logits validasi. |
| Retrieval SOP (Hybrid RAG) | `intfloat/multilingual-e5-small` (dense) + `BM25Okapi` (sparse) digabung lewat Reciprocal Rank Fusion (`k=60`), diranking ulang dengan `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, plus pre-retrieval unit filter. |
| Alur Agen & Memori | LangGraph 7 node (`input_guardrail` -> `orchestrator` -> `sentiment_analyst` -> `policy_rag` -> `resolution_agent` -> `self_corrector` -> `finalize`). Memakai 4 lapis memori: short-term (`MemorySaver`, 3 turn), semantik (ChromaDB + BM25), prosedural (`procedural_rules.yaml`), dan episodik Memento (SQLite WAL + ChromaDB `episodic_cases`). |
| Keamanan & HITL | Sensor PII berbasis regex sebelum ke LLM, blokir prompt injection secara lokal (tanpa memanggil API LLM), pengecekan ulang 4 kriteria oleh `self_corrector` (maks 1 revisi), flag `TINJAU_MANUAL` jika confidence `< 0.75`, dan draf tiket Pydantic v2 berstatus `PENDING_HUMAN_APPROVAL`. |
| Antarmuka | FastAPI (`api/main.py`) + React 19, TypeScript, Vite, dan Tailwind CSS (`frontend/`), terdiri dari 4 halaman (*Layanan*, *Tiket & Memori*, *Analitik*, *Evaluasi*) dan panel X-Ray di satu port (`localhost:8000`). Tersedia juga versi alternatif Streamlit (`app/streamlit_app.py`). |

## Hasil Evaluasi

### Sentimen & Retrieval RAG

| Pengujian | Konfigurasi | Hasil |
| :--- | :--- | :--- |
| Sentimen (`test.csv`, n=77) | TF-IDF (1,2-gram) + LinearSVC | Accuracy `77.92%`, F1-Macro `0.7794` |
| Sentimen (`test.csv`, n=77) | IndoBERT-v2 + Temperature Scaling (`T=2.1046`) | Accuracy `92.21%`, F1-Macro `0.9220` (`+14.26%` vs SVM), Test NLL `0.3730 -> 0.2604` (`-30.2%`) |
| RAG (`24` query) | Naive RAG (`chunk=1000`, dense-only, `45` chunk) | Doc Recall@1 `95.83%`, MRR@5 `0.9792`, latensi `15.19 ms` |
| RAG (`24` query) | Hybrid RRF (`chunk=450`, dense + BM25, `124` chunk) | Doc Recall@1 `100.0%`, KW Hit@3 `84.79%`, latensi `16.95 ms` |
| RAG (`24` query) | Advanced RAG (RRF + Cross-Encoder) | Doc Recall@1 `100.0%`, KW Hit@3 `91.04%`, latensi `45.14 ms` |
| RAG (`24` query) | Advanced + Unit Filter (mode produksi) | Doc Recall@1 `100.0%`, KW Hit@3 `92.08%`, latensi `46.15 ms` |

Pada uji E2E RAG, pemecahan dokumen yang lebih kecil di mode produksi memangkas panjang konteks sebesar `46.1%` dan menghemat token sekitar `16.1%` dibanding Naive RAG.

### Uji End-to-End Agen (25 Skenario) & Ablasi Memento

| Aspek | Hasil | Catatan |
| :--- | :--- | :--- |
| Task Completion Rate | `100.0%` (`25/25`) | Meliputi SOP multi-turn, keluhan + PII, ulasan ambigu, analitik admin, out-of-scope, dan adversarial |
| Routing & Validitas Tiket | `100.0%` / `100.0%` | SLA unit sesuai `procedural_rules.yaml` dan lolos skema Pydantic v2 |
| Guardrail PII & Injeksi | `100.0%` pada skenario uji | `0` kebocoran PII dan `0` bypass; injeksi dihentikan lokal (`0` token LLM) |
| Skor LLM-as-a-Judge (n=22) | `9.93 / 10` (`22/22` Good) | Kategori `ADMIN_ANALYTICS`: Judge `9.67/10`, ROUGE-L `0.1311`, BLEU `0.0364` |
| Ablasi Memento CBR (5 kasus) | Konsistensi `6.20 -> 10.00` (`+3.80/10`) | Pemanfaatan *lesson learned* naik `60% -> 100%`; tambahan latensi retrieval lokal `+22.3 ms` |
| Latensi & Token | Median `4.44 dtk`, rata-rata `2.305` token/tugas | Mean warm `7.05 dtk`; P95 `29.70 dtk` akibat retry 429 pada `SC06` & `SC16` (Free Tier, biaya aktual `Rp 0`) |

### Catatan & Keterbatasan

- **Bias juri LLM:** Penjawab dan penilai memakai keluarga model yang sama (`gemini-3.5-flash-lite`), sehingga skor `9.93/10` perlu dibaca hati-hati. Ke depannya perlu juri lintas model atau penilaian manusia.
- **ROUGE-L/BLEU rendah pada analitik admin:** Skor leksikal (`0.1311` / `0.0364`) kontras dengan skor juri (`9.67/10`) karena jawaban ditulis sebagai laporan bernomor, sedangkan acuan berbentuk satu paragraf.
- **Latensi Memento:** Angka waktu total pada skenario `MEM03__OFF` ikut melonjak karena *retry rate limit*, sehingga tidak dapat dibaca seolah Memento mempercepat waktu respons total; beban tambah lokalnya hanya sekitar `+22.3 ms` di tahap retrieval.
- **Ekor latensi Free Tier & kalibrasi sampel kecil:** Nilai P95 `29.70 dtk` dipicu *backoff 429* di 2 skenario (`SC06`, `SC16`). Pada evaluasi kalibrasi, Test NLL turun tajam tetapi ECE sedikit bergeser (`0.0710 -> 0.0911`) karena ukuran data uji yang kecil (`77` ulasan).

Detail lengkap per kategori, analisis error, dan grafik tersimpan di [eval_results/EVALUATION_REPORT.md](eval_results/EVALUATION_REPORT.md).

## Struktur Folder

```text
agentic-campus/
├── api/                  # Server FastAPI (main.py) dan skema Pydantic v2 (schemas.py)
├── frontend/             # SPA React 19 + TypeScript + Vite + Tailwind CSS
│   └── src/
│       ├── components/   # AgenticLogo, Sidebar, Badge, AgentInspectorDrawer
│       ├── screens/      # StudentService, TicketsMemory, Analytics, Evaluation
│       ├── lib/api.ts    # HTTP client untuk endpoint FastAPI
│       └── types/api.ts  # Tipe respons API
├── src/
│   ├── config.py         # Path terpusat, SEED=42, ambang kalibrasi, parameter model
│   ├── nlp/              # data_audit.py, train_indobert.py, sentiment_service.py
│   ├── rag/              # ingestion.py (ChromaDB + BM25), retriever.py (RRF + Cross-Encoder)
│   ├── llm/              # gemini_client.py (rate limiter, retry backoff, telemetri)
│   ├── guardrails/       # security.py (redaksi PII & deteksi prompt injection)
│   ├── memory/           # procedural_rules.yaml, case_memory.py (SQLite WAL + ChromaDB)
│   ├── tools/            # ticket_tool.py (HITL), analytics_tool.py (batch 510 ulasan)
│   └── agents/           # state.py, nodes.py, graph.py (LangGraph)
├── app/                  # Fallback UI Streamlit (streamlit_app.py)
├── data/
│   ├── raw/              # Dataset awal & intents.json
│   ├── processed/        # Dataset_UIN_clean.csv, train/val/test.csv, audit_log.json
│   ├── kb_sop/           # 8 dokumen SOP layanan akademik (.md)
│   └── eval/             # Query RAG (24) & skenario agen (25)
├── eval/                 # Skrip benchmark Fase 2-4 & generator laporan
├── eval_results/         # JSON/CSV metrik, grafik PNG, dan EVALUATION_REPORT.md
├── scripts/              # verify_web_api.py (uji cepat endpoint & reset DB demo)
├── models/               # Bobot IndoBERT-v2 & calibration.json (di-ignore Git)
├── storage/              # ChromaDB, bm25_index.pkl, campus_agent.db, hf_cache (di-ignore Git)
├── .env.example          # Template environment variable
├── requirements.txt
├── run_web.ps1           # Launcher utama (FastAPI + React)
└── run_app.ps1           # Launcher alternatif (Streamlit)
```

## Cara Menjalankan (Windows PowerShell)

Prasyarat: Python `3.11+`, Node.js `20+` dengan `npm`, dan API key Google AI Studio (`GEMINI_API_KEY`).

### 1. Clone & Setup Environment

```powershell
git clone https://github.com/boriqq/agentic-campus.git
cd agentic-campus
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Isi `GEMINI_API_KEY` di dalam file `.env`.

### 2. Bangun Model & Indeks RAG

Folder `models/` dan `storage/` tidak ikut di-push ke GitHub, jadi kedua skrip wajib di bawah ini perlu dijalankan sekali pada *fresh clone*. Dataset bersih di `data/processed/` sudah tersedia di repo, sehingga `data_audit.py` hanya opsional.

```powershell
$env:HF_HOME = "storage\hf_cache"
$env:USE_HUB_KERNELS = "0"

# Opsional: jalankan ulang audit dan split dataset
python src/nlp/data_audit.py

# Wajib: latih IndoBERT-v2 + kalibrasi suhu
python src/nlp/train_indobert.py

# Wajib: bangun indeks ChromaDB + BM25 dari 8 dokumen SOP
python src/rag/ingestion.py
```

Dua variabel environment di atas diperlukan saat menjalankan `train_indobert.py` agar cache HuggingFace masuk ke `storage/hf_cache/` dan kompatibel dengan versi `transformers` proyek (`ingestion.py` dan `run_web.ps1` sudah mengaturnya otomatis). Database SQLite `storage/campus_agent.db`, 5 kasus awal Memento, dan model reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` akan dibuat otomatis saat startup pertama API (atau manual lewat `python src/memory/case_memory.py`).

### 3. Build Frontend & Jalankan Aplikasi

```powershell
npm --prefix frontend install
npm --prefix frontend run build
.\run_web.ps1
```

Aplikasi berjalan di `http://localhost:8000` (dokumentasi API di `http://localhost:8000/docs`).

Opsi lain:
- Mode dev (Vite HMR + reload FastAPI): `.\run_web.ps1 -Dev` (`http://localhost:5173`)
- Versi fallback Streamlit: `.\run_app.ps1` (`http://localhost:8501`)
- Uji otomatis API & reset database demo: `.\.venv\Scripts\python.exe scripts/verify_web_api.py`

## Endpoint API (`api/main.py`)

| Metode | Path | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Status kesiapan model (`F1`, `T`), jumlah chunk RAG, kasus Memento, tiket pending, dan model LLM aktif. |
| `POST` | `/api/chat` | Menjalankan alur LangGraph untuk satu pesan mahasiswa lengkap dengan trace X-Ray, sitasi SOP, draf tiket, latensi, dan token. |
| `GET` | `/api/tickets` | Ringkasan dan daftar tiket eskalasi (mendukung filter `status` dan pencarian `q`). |
| `POST` | `/api/tickets/{ticket_id}/approve` | Menyetujui tiket HITL (`APPROVED`) sekaligus menyimpan kasusnya ke SQLite dan ChromaDB (`episodic_cases`). |
| `POST` | `/api/tickets/{ticket_id}/reject` | Menolak tiket (`REJECTED`) beserta catatan verifikator. |
| `GET` | `/api/memento` | Daftar kasus historis di Memori Episodik Memento dan status sinkronisasi SQLite/ChromaDB. |
| `POST` | `/api/demo/reset` | Mengosongkan tiket/log uji coba dan mengembalikan Memento ke 5 kasus awal. |
| `POST` | `/api/analytics/batch` | Analisis sentimen batch IndoBERT-v2, IKM proksi, pemetaan unit & SERVQUAL, dan 10 keluhan prioritas (default 510 ulasan atau CSV unggahan). |
| `POST` | `/api/analytics/policy-report` | Menyusun laporan kebijakan berbasis rute `ADMIN_ANALYTICS` dengan rujukan `SOP-07` dan `SOP-08`. |
| `GET` | `/api/eval/summary` | Metrik Fase 1, 2, dan 4, histogram latensi 25 skenario, serta catatan diskusi kritis. |
<<<<<<< HEAD
| `GET` | `/api/eval/report-download` | Mengunduh `eval_results/EVALUATION_REPORT.md`. |
=======
| `GET` | `/api/eval/report-download` | Mengunduh `eval_results/EVALUATION_REPORT.md`. |
>>>>>>> 7b5cd3220cf47de4c647c60ba57b263886df3bc8
