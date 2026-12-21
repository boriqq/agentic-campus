---
doc_id: SOP-07-PENGADUAN-SLA
title: SOP Kanal Pengaduan Mahasiswa, Klasifikasi SLA, Routing Eskalasi, dan Human-in-the-Loop
unit: BAK / Fakultas
secondary_unit: Bagian Umum
aspek_layanan: Administrasi & Layanan Akademik
dimensi_servqual: Responsiveness
kategori: Pengaduan & Eskalasi Layanan
version: "1.0"
note: Curated institutional SOP knowledge base untuk simulasi sistem Agentic Campus UIN SGD Bandung.
---

# SOP Kanal Pengaduan Mahasiswa, Klasifikasi SLA, Routing Eskalasi, dan Human-in-the-Loop

> **Catatan:** Dokumen ini merupakan *curated institutional SOP knowledge base* untuk simulasi sistem **Agentic Campus UIN Sunan Gunung Djati Bandung**.

## Kanal Resmi Pengaduan, Keluhan, dan Saran Mahasiswa

Setiap mahasiswa, orang tua, maupun civitas akademika berhak menyampaikan keluhan, pengaduan pelayanan buruk, atau saran perbaikan kualitas layanan secara aman dan terpantau melalui kanal resmi berikut:

1. **Sistem Agentic Campus / Formulir Pengaduan Online** (24 jam daring, otomatis menghasilkan nomor tiket pelaporan).
2. **Email Resmi Pengaduan Layanan:** `pengaduan@uinsgd.ac.id` atau email unit terkait (`bak@uinsgd.ac.id`, `helpdesk-ptipd@uinsgd.ac.id`).
3. **Kotak Saran Fisik** yang tersedia di lobi Gedung Rektorat (BAK), tiap Tata Usaha Fakultas, UPT Perpustakaan, dan Pusat Bahasa (LC).
4. **Loket Pengaduan Langsung** di Bagian Akademik/Kemahasiswaan (Senin–Jumat pukul 08.00–15.00 WIB).

Laporan yang efektif wajib mencantumkan minimal: identitas pelapor/NIM (atau opsi anonim untuk saran umum), unit/lokasi kejadian, kronologi singkat, waktu kejadian, dan bukti pendukung (foto/tangkapan layar) bila ada.

## Klasifikasi Prioritas dan Standar Waktu Penanganan (SLA)

Setiap tiket pengaduan diklasifikasikan berdasarkan urgensi dampak terhadap proses akademik maupun kenyamanan lingkungan kampus:

- **Prioritas 1 — Kritis / Darurat Akademik & IT (Respon ≤ 2 jam kerja, Resolusi ≤ 24 jam):** Server SALAM/E-Knows *down* massal saat KRS/ujian, akun ujian terkunci, kendala keamanan serius, atau layanan kesehatan klinik darurat.
- **Prioritas 2 — Tinggi / Keluhan Layanan Akademik & Etika Staf (Respon ≤ 1 hari kerja, Resolusi 2–3 hari kerja):** Keterlambatan penerbitan surat/transkrip melebihi SLA, nilai belum sinkron mendekati sidang, pelayanan staf/petugas tidak ramah atau tidak sesuai SOP, serta kendala AC/audio ruang tes LC.
- **Prioritas 3 — Normal / Fasilitas Umum & Lingkungan Kampus (Respon ≤ 2 hari kerja, Resolusi 3–7 hari kerja):** Kebersihan toilet/mushola, kerusakan kursi ruang kelas atau lift, kekurangan penunjuk arah gedung, pengelolaan parkir & kemacetan acara wisuda, sampah di area kampus, atau saran pengembangan fasilitas.

## Aturan Routing Eskalasi Tiket ke Unit Penanggung Jawab

Sistem **Agentic Campus** memetakan setiap keluhan mahasiswa secara otomatis berdasarkan aspek layanan dan unit tujuan agar tiket langsung diterima pihak yang berwenang:

1. **PTIPD:** Keluhan portal SALAM, KRS/KHS error, captcha/login, E-Knows (presensi, tugas, kuis), jaringan WiFi kampus, akun SSO, dan server *down*.
2. **Pusat Bahasa (LC):** Keluhan pendaftaran tes TOEFL/TOAFL, jadwal sesi/kursus bahasa, audio/komputer ruang tes LC, keterlambatan hasil, dan revisi sertifikat bahasa.
3. **UPT Perpustakaan:** Keluhan katalog OPAC/repository, peminjaman dan denda buku, fasilitas ruang baca/loker, dan pengurusan Surat Bebas Pustaka.
4. **BAK / Fakultas:** Keluhan administrasi akademik (jam loket TU, surat aktif kuliah, transkrip, legalisir, revisi nilai, cuti akademik, jadwal bimbingan, UKT/beasiswa, pelayanan staf kemahasiswaan, dan layanan klinik kesehatan kampus).
5. **Bagian Umum (Rumah Tangga & Keamanan Kampus):** Keluhan fasilitas fisik umum dan lingkungan kampus (lahan parkir & rekayasa lalu lintas wisuda, kebersihan toilet/mushola/sampah, kerusakan gedung/AC/lift, penunjuk arah gedung, serta evaluasi SOP petugas keamanan/satpam).

Jika tiket belum ditindaklanjuti melewati batas SLA tingkat unit, sistem melakukan **eskalasi berjenjang**: Hari ke-1 lewat SLA ke **Kepala Subbagian/Koordinator Unit**, dan jika masih belum selesai dalam 3 hari kerja berikutnya dieskalasikan ke **Kepala Biro / Wakil Dekan / Pimpinan Universitas**.

## Mekanisme Human-in-the-Loop (HITL) dan Ambang Confidence AI

Untuk menjaga akurasi triase otomatis dan mencegah kesalahan penanganan keluhan sensitif, sistem menerapkan kebijakan **Human-in-the-Loop (HITL)** berbasis probabilitas terkalibrasi model IndoBERT-v2:

1. **`TINJAU_MANUAL` (Confidence Terkalibrasi < 0.75):** Apabila model sentimen menghasilkan skor kepercayaan terkalibrasi di bawah **0.75** (misalnya kalimat ambigu, sarkasme, atau sentimen campuran seperti *"gedung mantap tapi kebersihan kurang"*), tiket **tidak dieksekusi otomatis** melainkan masuk antrean **Verifikasi Operator Manusia (Admin BAK / Helpdesk)** sebelum dieskalasikan.
2. **`PERLU_DITINDAK` (Sentimen Negatif dengan Confidence ≥ 0.75):** Sistem otomatis membuat draf tiket pengaduan terstruktur lengkap dengan klasifikasi aspek layanan, dimensi SERVQUAL, prioritas SLA, dan routing unit tujuan.
3. **`NORMAL` (Sentimen Positif / Netral dengan Confidence ≥ 0.75):** Sistem menjawab pertanyaan informasi berdasarkan SOP resmi atau mencatat apresiasi/saran ke dalam basis data analitik Indeks Kepuasan Mahasiswa (IKM).

## Unit Penanggung Jawab dan Kontak Layanan

- **Koordinator Pengaduan Layanan Akademik & HITL:** **BAK / Fakultas** (`pengaduan@uinsgd.ac.id`, Gedung Rektorat Kampus 1 Cibiru).
- **Penanganan Fasilitas Fisik, Parkir, Kebersihan, dan Keamanan:** **Bagian Umum** (Biro AUPK UIN SGD Bandung, Senin–Jumat pukul 08.00–15.00 WIB).
