# Agentic — Layanan Akademik & Pengaduan Mahasiswa (UIN Sunan Gunung Djati Bandung)

**Agentic** adalah platform dukungan layanan akademik dan analitik pengaduan mahasiswa pada studi kasus UIN Sunan Gunung Djati Bandung (Proyek UAS Natural Language Processing — CPMK0503). Sistem ini mengintegrasikan orkestrasi Multi-Agent berbasis LangGraph, klasifikasi sentimen IndoBERT-v2 terkalibrasi secara lokal, pencarian prosedur Hybrid RAG pada 8 dokumen SOP kampus, serta Memori Episodik Memento berbasis Case-Based Reasoning (CBR) di balik antarmuka web FastAPI dan React.

---

## 1. Arsitektur & Komponen Utama

| Komponen | Implementasi Teknis | Metrik / Spesifikasi Aktual |
| :--- | :--- | :--- |
| **Klasifikasi & Kalibrasi** | Fine-tuning `indobenchmark/indobert-base-p1` lokal + *Post-Hoc Temperature Scaling* (`scipy.optimize`) pada data bersih (`510` ulasan, *zero overlap*) | Test Accuracy `92.21%`, F1-Macro `0.9220` (`+14.26%` vs TF-IDF + LinearSVC `0.7794`), suhu optimal `T = 2.1046`, Test NLL `0.3730 -> 0.2604` (`-30.2%`) |
| **Retrieval SOP (Hybrid RAG)** | Dense `intfloat/multilingual-e5-small` + Sparse `BM25Okapi` + Reciprocal Rank Fusion (`k = 60`) + Cross-Encoder `mmarco-mMiniLMv2-L12-H384-v1` + Pre-Retrieval Unit Filter | `124 chunks` dari `8` dokumen SOP (`chunk_size=450`, `overlap=80`), Doc Recall@1 `100%`, KW Hit@3 `92.1%`, pengurangan ukuran konteks `-46.1%`, penghematan token `-16.1%` |
| **Orkestrasi & 4 Lapis Memori** | Graph 7-node LangGraph (`input_guardrail -> orchestrator -> sentiment_analyst -> policy_rag -> resolution_agent -> self_corrector -> finalize`) | 1) Short-Term (`MemorySaver`, 3 turn), 2) Semantic (ChromaDB + BM25), 3) Procedural (`procedural_rules.yaml`), 4) Episodic Memento CBR (SQLite WAL + ChromaDB `episodic_cases`) |
| **Guardrail & HITL** | Sensor PII regex pra-LLM, deteksi Prompt Injection deterministik, *self-correction loop* 4 kriteria (maks 1x revisi), dan tiket Pydantic v2 | Redaksi NIM/HP/NIK/email `100%`, blokir injeksi `100%` (`0` token LLM), flag `TINJAU_MANUAL` jika confidence `< 0.75`, tiket eskalasi berstatus `PENDING_HUMAN_APPROVAL` |
| **Antarmuka Web** | REST API **FastAPI** (`api/main.py`) + SPA **React 19, TypeScript, Vite, Tailwind CSS** (`frontend/`), serta fallback **Streamlit** (`app/streamlit_app.py`) | 4 layar operasional (*Layanan*, *Tiket & Memori*, *Analitik*, *Evaluasi*) + panel *Inspeksi Agen (X-Ray)*, disajikan satu port di `http://localhost:8000` |

---

## 2. Ringkasan Hasil Evaluasi (CPMK0503)

### A. Klasifikasi Sentimen & Ablasi Retrieval RAG

| Pengujian | Konfigurasi | Metrik Utama | Hasil |
| :--- | :--- | :--- | :--- |
| **Klasifikasi Sentimen (`test.csv`, `n = 77`)** | Baseline TF-IDF (1,2-gram) + LinearSVC | Accuracy / F1-Macro | `77.92%` / `0.7794` |
| **Klasifikasi Sentimen (`test.csv`, `n = 77`)** | IndoBERT-v2 + Temperature Scaling (`T = 2.1046`) | Accuracy / F1-Macro / Test NLL | `92.21%` / `0.9220` / `0.2604` (turun dari `0.3730`) |
| **Ablasi RAG (`24` Queries)** | Naive RAG (`chunk=1000`, Dense-only) | Doc Recall@1 / MRR@5 / Latensi | `95.83%` / `0.9792` / `15.19 ms` |
| **Ablasi RAG (`24` Queries)** | Hybrid RRF (`chunk=450`, Dense + BM25) | Doc Recall@1 / KW Hit@3 / Latensi | `100.0%` / `84.79%` / `16.95 ms` |
| **Ablasi RAG (`24` Queries)** | Advanced RAG (Hybrid RRF + Cross-Encoder) | Doc Recall@1 / KW Hit@3 / Latensi | `100.0%` / `91.04%` / `45.14 ms` |
| **Ablasi RAG (`24` Queries)** | Advanced RAG + Pre-Retrieval Unit Filter | Doc Recall@1 / KW Hit@3 / Latensi | `100.0%` / `92.08%` / `46.15 ms` |

### B. Evaluasi End-to-End 25 Skenario Agen & Ablasi Memento CBR

| Dimensi Evaluasi | Hasil Aktual | Catatan Teknis |
| :--- | :--- | :--- |
| **Task Completion Rate (TCR)** | `100.0%` (`25/25` skenario) | Mencakup 6 kategori: SOP multi-turn, keluhan + PII, ulasan ambigu, analitik admin, out-of-scope, dan adversarial |
| **Akurasi Routing & Validitas Tiket** | `100.0%` / `100.0%` | Seluruh tiket keluhan tervalidasi skema Pydantic v2 dengan SLA unit sesuai `procedural_rules.yaml` |
| **Skor LLM-as-a-Judge (`n = 22`)** | `9.93 / 10` (`22/22 Good`) | Rata-rata kategori `ADMIN_ANALYTICS`: Judge `9.67/10` (ROUGE-L `0.1311`, BLEU `0.0364`) |
| **Ablasi Memento CBR (`5` Kasus)** | Konsistensi `+3.80 / 10` (`6.20 -> 10.00`) | Pemanfaatan *lesson learned* naik `60% -> 100%` (`+40%`); tambahan latensi retrieval lokal `+22.3 ms` |
| **Guardrail PII & Prompt Injection** | `100.0%` (`0` kebocoran, `0` bypass) | Prompt injection dihentikan langsung di `input_guardrail` tanpa memanggil API LLM |
| **Distribusi Latensi & Efisiensi Token** | Median warm `4.44 dtk` · `2.305 token/tugas` | Mean warm `7.05 dtk`; `P95 29.70 dtk` akibat retry backoff 429 Free Tier pada `SC06` dan `SC16` (biaya aktual `Rp 0`) |

Rincian hasil pengujian per kategori, tabel analisis kesalahan, serta 4 catatan diskusi kritis dan keterbatasan metodologis (potensi bias juri satu keluarga model, perbedaan metrik leksikal ROUGE-L/BLEU terhadap penilaian semantik, pemisahan efek backoff 429 pada latensi Memento, serta ekor latensi kuota Free Tier) terdokumentasi di [eval_results/EVALUATION_REPORT.md](eval_results/EVALUATION_REPORT.md).

---

## 3. Struktur Direktori

```text
agentic-campus-nlp/
├── api/
│   ├── __init__.py
│   ├── main.py                     # Server FastAPI (11 endpoint REST + static SPA mount)
│   └── schemas.py                  # Skema Pydantic v2 untuk kontrak request/response API
├── frontend/
│   ├── index.html                  # Entry HTML SPA (Inter & JetBrains Mono)
│   ├── package.json                # Konfigurasi React 19, TypeScript, Vite, Tailwind CSS
│   ├── vite.config.ts              # Konfigurasi build & dev proxy /api -> :8000
│   └── src/
│       ├── App.tsx                 # Shell aplikasi 2-tier (Icon Rail, Sidebar, Inset Canvas)
│       ├── index.css               # Token CSS Linear Dark Matte & tipografi tabular
│       ├── lib/api.ts              # Klien HTTP bertipe untuk seluruh endpoint FastAPI
│       ├── types/api.ts            # Definisi tipe TypeScript respons backend
│       ├── components/             # AgenticLogo, Sidebar, Badge, AgentInspectorDrawer
│       └── screens/                # StudentService, TicketsMemory, Analytics, Evaluation
├── src/
│   ├── config.py                   # Konfigurasi path, SEED=42, ambang kalibrasi, tarif referensi
│   ├── nlp/                        # data_audit.py, train_indobert.py, sentiment_service.py
│   ├── rag/                        # ingestion.py (ChromaDB + BM25), retriever.py (RRF + Reranker)
│   ├── llm/                        # gemini_client.py (rate limiter, exponential backoff, telemetri)
│   ├── guardrails/                 # security.py (redaksi PII & deteksi prompt injection)
│   ├── memory/                     # procedural_rules.yaml, case_memory.py (SQLite WAL + ChromaDB)
│   ├── tools/                      # ticket_tool.py (HITL tiket), analytics_tool.py (batch 510 ulasan)
│   └── agents/                     # state.py, nodes.py, graph.py (LangGraph Multi-Agent)
├── app/
│   └── streamlit_app.py            # Antarmuka fallback 4-tab Streamlit
├── data/
│   ├── raw/                        # Dataset mentah ulasan & intents.json
│   ├── processed/                  # Dataset_UIN_clean.csv (510 baris), train/val/test.csv, audit_log.json
│   ├── kb_sop/                     # 8 dokumen SOP layanan akademik UIN SGD Bandung (.md)
│   └── eval/                       # rag_eval_queries.json (24) & agent_eval_scenarios.json (25)
├── eval/                           # Skrip benchmark Fase 2-4 & generator grafik/laporan
├── eval_results/                   # Metrik JSON/CSV, 6 grafik PNG 300 DPI, EVALUATION_REPORT.md
├── scripts/
│   └── verify_web_api.py           # Skrip uji otomatis SPA, FastAPI TestClient, & reset DB demo
├── models/indobert_sentimen_v2/    # Bobot model lokal & calibration.json (diabaikan Git)
├── storage/                        # chroma_db/, bm25_index.pkl, campus_agent.db, hf_cache/ (diabaikan Git)
├── .env.example                    # Template konfigurasi environment tanpa kredensial
├── requirements.txt                # Daftar dependensi Python
├── run_web.ps1                     # Peluncur utama aplikasi web FastAPI + React
└── run_app.ps1                     # Peluncur fallback Streamlit
```

---

## 4. Cara Instalasi & Menjalankan (Windows PowerShell)

### Prasyarat
- Python `3.11+`
- Node.js `20+` dan `npm`
- Kunci API Google AI Studio (`GEMINI_API_KEY`)

### 1. Setup Environment Python & Konfigurasi `.env`
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Buka file `.env` dan isi `GEMINI_API_KEY` dengan kunci API yang valid.

### 2. Membangun Model (`models/`) & Indeks RAG (`storage/`) pada Fresh Clone
Karena direktori `models/` dan `storage/` dikecualikan di `.gitignore`, jalankan langkah berikut sebelum menyalakan server web pada *fresh clone* (dataset teraudit di `data/processed/` sudah tersedia di repositori, sehingga `data_audit.py` bersifat opsional):
```powershell
$env:HF_HOME = "storage\hf_cache"
$env:USE_HUB_KERNELS = "0"

# Opsional: jalankan ulang audit & split dataset (data/processed/ sudah ada di repo)
python src/nlp/data_audit.py

# Wajib pada fresh clone: latih IndoBERT-v2 + kalibrasi -> models/indobert_sentimen_v2/ & calibration.json
python src/nlp/train_indobert.py

# Wajib pada fresh clone: bangun indeks ChromaDB + BM25 -> storage/chroma_db/ & storage/bm25_index.pkl
python src/rag/ingestion.py
```
Catatan teknis:
- Pengaturan `$env:HF_HOME` dan `$env:USE_HUB_KERNELS` di atas diperlukan saat menjalankan `train_indobert.py` agar bobot model dari HuggingFace tersimpan di `storage/hf_cache/` dan kompatibel dengan `transformers 5.27`; skrip `ingestion.py` dan `run_web.ps1` sudah menyetel variabel tersebut secara otomatis.
- Database SQLite `storage/campus_agent.db`, 5 kasus awal Memento (`episodic_cases`), dan model reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (diunduh ke `storage/hf_cache/`) akan diinisialisasi otomatis saat startup pertama API (atau dapat dijalankan manual lewat `python src/memory/case_memory.py`).

### 3. Instalasi & Build Frontend React
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

### 4. Menjalankan Aplikasi Web
- **Mode Produksi Satu Port (Direkomendasikan):**
  ```powershell
  .\run_web.ps1
  ```
  Aplikasi web tersedia di `http://localhost:8000` dan dokumentasi OpenAPI/Swagger di `http://localhost:8000/docs`.

- **Mode Pengembangan (Vite HMR + FastAPI Auto-Reload):**
  ```powershell
  .\run_web.ps1 -Dev
  ```
  Frontend HMR berjalan di `http://localhost:5173` dengan proxy `/api` ke `http://127.0.0.1:8000`.

- **Mode Fallback Streamlit:**
  ```powershell
  .\run_app.ps1
  ```
  Aplikasi Streamlit berjalan di `http://localhost:8501`.

- **Verifikasi Otomatis Endpoint & Reset Database Demo:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/verify_web_api.py
  ```

---

## 5. Daftar Endpoint REST API (`api/main.py`)

| Metode | Path | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Mengembalikan metrik kesiapan model IndoBERT-v2 (`F1`, `T`), jumlah chunk RAG, jumlah kasus Memento, tiket pending, dan model LLM aktif. |
| `POST` | `/api/chat` | Menjalankan eksekusi Multi-Agent LangGraph untuk satu giliran pesan mahasiswa beserta jejak X-Ray, sitasi SOP, tiket eskalasi, latensi, dan token. |
| `GET` | `/api/tickets` | Mengambil ringkasan jumlah tiket per status dan daftar tiket eskalasi dengan dukungan filter `status` serta pencarian kata kunci `q`. |
| `POST` | `/api/tickets/{ticket_id}/approve` | Menyetujui tiket HITL (`APPROVED`) dan otomatis menyimpan kasus terselesaikan ke SQLite `case_memory` serta ChromaDB `episodic_cases`. |
| `POST` | `/api/tickets/{ticket_id}/reject` | Menolak tiket eskalasi (`REJECTED`) beserta catatan alasan penolakan verifikator. |
| `GET` | `/api/memento` | Mengambil seluruh daftar kasus historis pada Memori Episodik Memento beserta jumlah sinkronisasi SQLite dan ChromaDB. |
| `POST` | `/api/demo/reset` | Mengosongkan tiket/log interaksi uji coba dan mengembalikan Memori Memento ke 5 kasus *seed* awal. |
| `POST` | `/api/analytics/batch` | Menjalankan analisis sentimen batch IndoBERT-v2, IKM proksi, pemetaan unit & SERVQUAL, serta 10 keluhan prioritas (dataset bawaan 510 ulasan atau unggahan CSV). |
| `POST` | `/api/analytics/policy-report` | Menyusun laporan kebijakan eksekutif Markdown melalui rute `ADMIN_ANALYTICS` dengan rujukan wajib `SOP-07` dan `SOP-08`. |
| `GET` | `/api/eval/summary` | Mengambil seluruh metrik aktual Fase 1, Fase 2, dan Fase 4, histogram distribusi latensi 25 skenario, serta 4 catatan diskusi kritis. |
| `GET` | `/api/eval/report-download` | Mengunduh file laporan evaluasi lengkap `eval_results/EVALUATION_REPORT.md` sebagai lampiran Markdown. |
