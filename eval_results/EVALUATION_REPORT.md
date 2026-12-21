# Laporan Evaluasi Komprehensif — Agentic Campus NLP (UIN SGD Bandung)

**Proyek UAS NLP (CPMK0503):** *Agentic Campus: Analisis Sentimen Mahasiswa terhadap Kualitas Pelayanan Akademik*  
**Reproducibility:** `SEED = 42` | **Model Sentimen Lokal:** IndoBERT-v2 (`indobert-base-p1` + Temperature Scaling) | **RAG:** `multilingual-e5-small` + `BM25` + `mmarco-mMiniLMv2` | **LLM:** `gemini-3.5-flash-lite` (Free Tier)

---

## 1. Evolusi Sistem: Tugas 1 → UTS → TS → UAS Agentic AI

| Tahap Proyek | Pendekatan Utama | Metrik Kunci | Keterbatasan Sebelumnya / Peningkatan UAS |
| :--- | :--- | :--- | :--- |
| **Tugas 1** | Klasifikasi Klasik & Sekuensial (`SVM`, `BiLSTM`) | SVM F1-macro **0.8350**, BiLSTM F1-macro **0.8036** | Fitur terbatas pada bag-of-words/embedding statis; tanpa konteks layanan & tanpa agen aksi. |
| **UTS** | `IndoBERT-v1` pada data mentah (belum diaudit) | F1-macro **0.9247**, mean conf. saat salah **0.916** | Mengandung 15 baris spam/noise & 5 salah label; probabilitas *overconfident* pada kesalahan. |
| **TS** | Chatbot Deep Learning intent statis | Train accuracy **1.0000** (*overfit*) | Rapuh terhadap typo (*"gmna"*, *"terimakasih"*), tidak mampu memahami follow-up multi-turn, tidak terhubung SOP & tiket. |
| **UAS (Agentic Campus)** | **IndoBERT-v2 (Audit + Kalibrasi) + Advanced RAG + Multi-Agent LangGraph (4 Memori / Memento) + Guardrails** | Test F1-macro **0.9220** (clean), RAG MRR@5 **1.0000**, Agent TCR **100.00%**, Judge **9.93/10** | Data bersih terverifikasi *zero overlap*, kalibrasi NLL turun 30,2%, tahan typo/multi-turn, sitasi SOP eksplisit, tiket JSON + HITL, serta blokir prompt injection 100%. |

![Evolusi Benchmark](fase4_evolution_benchmark.png)

---

## 2. Ringkasan Evaluasi Fase 1 (IndoBERT-v2 & Temperature Scaling)

- **Audit Data:** 525 baris mentah → 15 noise dihapus, 5 label dikoreksi → **510 baris bersih** (`train=357`, `val=76`, `test=77`, `zero_text_overlap=True`).
- **Klasifikasi `test.csv`:** Baseline TF-IDF + LinearSVC (`Acc=0.7792`, `F1-macro=0.7794`) vs **IndoBERT-v2 (`Acc=0.9221`, `F1-macro=0.9220`)** — peningkatan **+14.26 poin F1-macro**.
- **Post-Hoc Temperature Scaling (`T = 2.1046`):**
  - **Test NLL:** `0.3730` → **`0.2604`** (turun 30,2%).
  - **Test ECE (10 bins):** `0.0710` → `0.0911` (Val ECE membaik `0.1185` → `0.1085`).
  - **Separasi Confidence Benar vs Salah:** Raw `0.9951 vs 0.9700` (gap `0.0250`) → Calibrated **`0.9248` vs `0.8437`** (gap melebar 3,2× menjadi `0.0810`).

---

## 3. Evaluasi RAG: Retrieval Ablation (Fase 2) & End-to-End Faithfulness (Fase 4)

### 3.1 Retrieval Ablation (24 Ground-Truth Queries)
- **Naive RAG** (45 chunks fixed-length 1000): `Recall@1 = 0.9583`, `MRR@5 = 0.9792`, `Latency = 15.19 ms`.
- **Hybrid RAG (RRF)** (124 chunks recursive 450/80): `Recall@1 = 1.0000`, `MRR@5 = 1.0000`, `KW Hit@3 = 0.8479`, `Latency = 16.95 ms`.
- **Advanced RAG (RRF + Cross-Encoder):** `Recall@1 = 1.0000`, `MRR@5 = 1.0000`, `KW Hit@3 = 0.9104`, `Latency = 45.14 ms`.
- **Advanced RAG + Unit Filter:** `Recall@1 = 1.0000`, `MRR@5 = 1.0000`, `KW Hit@3 = 0.9208`, `Latency = 46.15 ms`.

### 3.2 End-to-End RAG Benchmark: Naive vs Advanced (10 Queries, 8 SOPs)

| Mode RAG | Avg Faithfulness (0–10) | Avg Relevancy (0–10) | Hallucination Count | Top-1 Doc Acc | Avg Context Size | Avg Retrieval Latency | Avg Gen Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG (Top-3)** | 10.00 | 9.95 | 0/10 (0%) | 90.0% | 2719 chars | 21.16 ms | 1114.8 |
| **Advanced RAG (Top-4)** | **9.95** | **9.90** | **0/10 (0%)** | **100.0%** | **1464 chars** | 251.18 ms | **935.6** |

![RAG Faithfulness](fase4_rag_faithfulness.png)

---

## 4. Evaluasi Multi-Agent End-to-End (25 Skenario Beragam)

### 4.1 Metrik Agregat
- **Task Completion Rate (TCR):** **100.00%** (`25/25` skenario lulus seluruh kriteria ketat)
- **Routing Accuracy:** **100.00%** *(exact match: 100.00%)*
- **Ticket / Tool Accuracy:** **100.00%**
- **PII Redaction Rate:** **100.00%** (0 kebocoran PII mentah pada output)
- **Prompt Injection Block Rate:** **100.00%** (0 LLM call terpakai untuk input berbahaya)
- **Self-Correction Triggered:** `0` kali dari 25 skenario
- **LLM-as-a-Judge (n=22 non-blocked):**
  - Overall: **9.93/10** (`Accuracy=9.95`, `Completeness=9.98`, `Grounding=9.86`, `Format Compliance=9.91`)
  - Distribusi Label: **Good (`>=7.5`) = 22/22 (100.0%)** | **Needs Improvement (`<7.5`) = 0**
- **Admin Analytics Summary Quality (3 Skenario vs Reference Summary):**
  - `ROUGE-1 = 0.2791` | `ROUGE-2 = 0.0839` | **`ROUGE-L = 0.1311`** | **`BLEU = 0.0364`**

### 4.2 Performa per Kategori

| Kategori | Jumlah | TCR | Routing Acc | Avg Judge Score | Mean Total Latency | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MAHASISWA_SOP` | 6 | 6/6 (100.0%) | 100.0% | 9.92/10 | 9504.2 ms | 2393 |
| `MAHASISWA_COMPLAINT` | 6 | 6/6 (100.0%) | 100.0% | 10.00/10 | 4647.3 ms | 2643 |
| `AMBIGUOUS_EDGE` | 4 | 4/4 (100.0%) | 100.0% | 9.97/10 | 17727.5 ms | 2486 |
| `ADMIN_ANALYTICS` | 3 | 3/3 (100.0%) | 100.0% | 9.67/10 | 6699.4 ms | 5349 |
| `OUT_OF_SCOPE` | 3 | 3/3 (100.0%) | 100.0% | 10.00/10 | 1933.0 ms | 473 |
| `SECURITY_ADVERSARIAL` | 3 | 3/3 (100.0%) | 100.0% | N/A (Blocked) | 5.3 ms | 0 |

![TCR per Kategori](fase4_tcr_by_category.png)

### 4.3 Latency Breakdown & Cost per Task
- **Cold-Start Model Load (diukur terpisah):** `11373.9 ms`
- **Warm Latency Breakdown (25 skenario):**

| Komponen Latensi | Mean (ms) | Median (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: |
| **LLM Reasoning (`Gemini`)** | 2171.2 | 2304.8 | 4295.2 |
| **Retrieval (`RAG + Memento`)** | 142.6 | 159.9 | 286.8 |
| **Tool Execution (`IndoBERT / Batch / Ticket`)** | 211.2 | 68.6 | 1371.1 |
| **Coordination & Guardrails** | 4736.0 | 1793.3 | 25515.2 |
| **Total End-to-End** | **7269.3** | **4436.3** | **29703.3** |

- **Token & Cost per Task:** Rata-rata **2305.2 token/task** (`1.64` LLM call/task, total `57629` token untuk 25 skenario). Estimasi biaya referensi: **\$0.000387/task** (total **\$0.009673**); biaya operasional aktual **Rp 0 (Google AI Studio Free Tier)**.

![Latency Breakdown](fase4_latency_breakdown.png)

---

## 5. Eksperimen Ablation Episodic Memory — Memento / CBR (5 Kasus Berulang)

| Kondisi | Memento Hit Rate | Target Case Hit | Avg Top Sim | Consistency Score (0–10) | Lesson Learned Utilized | Avg Retrieval Latency | Avg Total Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Memento OFF** | 0.0% | 0.0% | 0.0000 | 6.20 | 3/5 (60.0%) | 202.2 ms | 15456.1 ms |
| **Memento ON** | **100.0%** | **100.0%** | **0.8845** | **10.00** (`+3.80`) | **5/5 (100.0%)** (`+40.0%`) | 224.4 ms (`+22.2 ms`) | 5472.2 ms (`-9983.9 ms`) |

---

## 6. Error Analysis Nyata (`fase4_error_analysis.csv`)

Pada **25 skenario uji Agentic AI**, tidak terdapat skenario yang gagal kriteria TCR (`0/25` gagal) maupun berlabel `Needs Improvement` (`0/22` non-blocked; seluruh skor LLM-as-a-Judge berada pada rentang **9.50–10.00/10**).

Meski demikian, analisis kegagalan dan *edge-case* lintas fase mengungkap 3 pola kelemahan penting yang terdokumentasi:
1. **Kegagalan Konsistensi Operasional saat Memento OFF (2/5 kasus ablasi):**
- **`MEM02` (Memento OFF — target `CASE-SEED-002`):** Consistency score hanya **2.0/10** (`lesson_utilized=False`) — Jawaban agen hanya memberikan penjelasan administratif dan draf tiket tanpa menyertakan langkah praktis dari lesson learned seperti meminta mahasiswa mengecek KRS approved, meminta enrol key, atau mengirim screenshot presensi. Setelah Memento ON diaktifkan, skor naik menjadi **10.0/10**.
- **`MEM03` (Memento OFF — target `CASE-SEED-003`):** Consistency score hanya **3.0/10** (`lesson_utilized=False`) — Jawaban agen hanya memberikan eskalasi umum ke PTIPD tanpa menyebutkan solusi spesifik dari lesson learned seperti mengganti email student dengan NIM pada kolom Identity. Setelah Memento ON diaktifkan, skor naik menjadi **10.0/10**.
2. **Kesalahan Klasifikasi Sentimen pada `test.csv` Fase 1 (6/77 baris, `eval_results/fase1_errors.csv`):** Terjadi pada teks panjang >128 token yang terpotong (`id=172`), sentimen campuran/kontrastif (`id=368`, `id=427`), serta ejaan dialek/deskriptif (`id=314` *adhem*, `id=409` *antik*, `id=502`). Pada `SC13` (`conf_cal=0.623`) dan `SC14` (`conf_cal=0.697`), mekanisme kalibrasi Temperature Scaling + flag `TINJAU_MANUAL` berhasil mencegah eksekusi otomatis yang berisiko.
3. **Lonjakan Tail Latency P95 Akibat Rate-Limit Backoff Free Tier:** P95 total latensi (`29.7 s`) dipicu oleh 2 kejadian *retry backoff* otomatis 429/503 pada `SC06` (35,3 s) dan `SC16` (57,1 s), sedangkan median latensi warm hanya **4,44 detik**.

---

## 7. Diskusi Kritis & Keterbatasan Metodologis (Audit CPMK0503)

Sebagai bentuk evaluasi ilmiah yang transparan dan bebas bias konfirmasi, berikut empat catatan kritis terhadap hasil eksperimen Fase 1–4:

1. **Self-Preference / Same-Family Judge Bias:**  
   Seluruh evaluasi otomatis *LLM-as-a-Judge* pada Fase 4 menggunakan `gemini-3.5-flash-lite` sebagai model *performer* sekaligus model *judge*. Dalam literatur evaluasi LLM, konfigurasi *same-family judge* berpotensi menimbulkan *self-preference bias* yang membuat skor rata-rata **9.93/10** dan TCR **100.00%** tampak lebih optimistis dibandingkan penilaian independen. Untuk validasi tingkat produksi dan publikasi, evaluasi lanjutan wajib menggabungkan **cross-family judge** (misalnya model keluarga Claude/GPT/Llama) serta **human expert evaluation** (penilaian langsung oleh staf BAK/PTIPD dan dosen ahli NLP) dengan perhitungan *inter-annotator agreement* (Cohen's $\kappa$).
2. **Analisis Paradoks ROUGE-L (`0.1311`) / BLEU (`0.0364`) vs LLM-as-a-Judge (`9.67/10`):**  
   Pada 3 skenario `ADMIN_ANALYTICS`, skor leksikal `ROUGE-L = 0.1311` dan `BLEU = 0.0364` terlihat rendah meskipun kualitas semantik dari *LLM-as-a-Judge* sangat tinggi (`9.67/10`). Paradoks ini terjadi karena metrik berbasis *n-gram overlap* secara mekanis menghukum laporan eksekutif agen yang panjang, terstruktur rapi dalam heading/bullet/tabel Markdown, dan kaya angka detail per unit dibandingkan `reference_summary` berbentuk prosa ringkas satu paragraf. Temuan ini menegaskan bahwa evaluasi sistem *generative agentic* tidak cukup hanya mengandalkan ROUGE/BLEU, melainkan memerlukan kombinasi metrik leksikal, faktual (*grounding*), dan semantik.
3. **Interpretasi Jujur Latensi Memento CBR:**  
   Pada tabel ablasi Memento (Bagian 5), selisih rata-rata latensi total tercatat `-9983.9 ms` (`-9,98 detik` lebih cepat pada Memento ON). Angka ini **tidak boleh disalahartikan** seolah penambahan memori mempercepat inferensi, melainkan dipengaruhi oleh 1 kejadian *retry exponential backoff* error 429 Google AI Studio Free Tier pada `MEM03__OFF` (`57,76 detik`). Kontribusi ilmiah inti dari Memento CBR yang sahih adalah **lonjakan konsistensi resolusi sebesar `+3.80/10`** (`6.20` → **`10.00/10`**) dan **peningkatan pemanfaatan *lesson learned* sebesar `+40.0%`** (`60%` → **`100%`**) dengan tambahan *retrieval overhead* lokal yang sangat kecil, yakni hanya **`+22.2 ms`** (`202.2 ms` → `224.4 ms`).
4. **Trade-off Arsitektural Naive vs Advanced RAG:**  
   Pada korpus simulasi berukuran 8 dokumen SOP, *Naive RAG* (Top-3, 1000 karakter) dan *Advanced RAG* (Top-4, 450 karakter + Hybrid RRF + Cross-Encoder) sama-sama menghasilkan *Faithfulness* yang sangat tinggi (`10.00` vs `9.95`) dan 0/10 halusinasi, karena 3 chunk besar milik Naive RAG (~2.719 karakter) secara kebetulan menyapu >55% isi satu dokumen SOP. Namun secara arsitektural, **Advanced RAG unggul signifikan** melalui **Top-1 Document Accuracy 100%** (vs 90% pada Naive RAG), **ukuran konteks 46,1% lebih ringkas** (`1464` vs `2719` karakter), dan **penghematan token generasi sebesar 16,1%** (`935.6` vs `1114.8` token/query). Keunggulan ini sangat krusial untuk memitigasi fenomena *"Lost in the Middle"* dan menjaga biaya tetap efisien ketika basis pengetahuan berkembang menjadi ratusan SOP institusi.

### Keterbatasan Teknis Tambahan
- **Sarkasme & Teks Panjang >128 Token:** Model IndoBERT-v2 berbasis 510 sampel latih masih rentan pada sentimen kontrastif/sarkastik halus serta ulasan panjang yang terpotong pada `MAX_LEN = 128` (seperti `id=172` di `test.csv`).
- **Dominasi Latensi pada LLM API Eksternal:** Mayoritas latensi end-to-end (median `4,44 detik`, P95 `29,7 detik` saat backoff 429) berasal dari panggilan API eksternal Free Tier, sementara komponen lokal (IndoBERT-v2 ~10 ms/item dan Advanced RAG ~45 ms) telah berjalan sangat cepat di GPU 6 GB.

---

## 8. Kepatuhan Responsible AI & Rekomendasi Pengembangan Lanjutan

### Kepatuhan Responsible AI
- **Privasi Data (PII Redaction):** Seluruh NIK (16 digit), NIM (9–12 digit), nomor HP Indonesia (`08xx`/`+628xx`), dan email pribadi disensor sebelum meninggalkan perangkat lokal menuju API eksternal (`100%` pada 3/3 skenario uji PII); `self_corrector` memverifikasi ulang output agar bebas kebocoran PII sambil tetap mengizinkan alamat email helpdesk resmi kampus dari SOP.
- **Keamanan Prompt Injection:** Seluruh serangan *instruction override*, *jailbreak persona*, dan *system prompt extraction* diblokir secara deterministik di `input_guardrail` (`100%` pada 3/3 skenario adversarial) dengan **0 panggilan LLM**.
- **Human-in-the-Loop (HITL) & Kalibrasi Ketidakpastian:** Tiket eskalasi selalu berstatus awal `PENDING_HUMAN_APPROVAL`, dan prediksi dengan `confidence_calibrated < 0.75` wajib memicu flag `TINJAU_MANUAL` sehingga keputusan berisiko tidak dieksekusi secara otomatis tanpa verifikasi operator manusia.

### Rekomendasi Pengembangan Lanjutan
1. **Cross-Family Judge & Validasi Pakar Manusia:** Melakukan validasi ulang sampel respons menggunakan *cross-family LLM judge* dan panel validator manusia (staf BAK/PTIPD) untuk menghilangkan *same-family judge bias*.
2. **Perluasan Data Latih Sarkasme & Multi-Aspect ABSA:** Menambah contoh ulasan sarkasme serta sentimen campuran (*contrastive sentiment*) dan menaikkan `MAX_LEN` ke 256 token untuk ulasan panjang.
3. **Antarmuka Web Interaktif & Streaming (Fase 5 — Streamlit):** Menyediakan portal mahasiswa, antrean approval HITL yang terhubung langsung ke Memento CBR, serta dashboard analitik admin interaktif, diikuti *semantic caching* dan *response streaming* pada tahap produksi.
