---
doc_id: SOP-03-WIFI-SSO
title: SOP Layanan Jaringan WiFi Kampus, Akun SSO, dan Infrastruktur IT
unit: PTIPD
secondary_unit: ""
aspek_layanan: Jaringan & Infrastruktur IT
dimensi_servqual: Reliability
kategori: Infrastruktur Jaringan & IT
version: "1.0"
note: Curated institutional SOP knowledge base untuk simulasi sistem Agentic Campus UIN SGD Bandung.
---

# SOP Layanan Jaringan WiFi Kampus, Akun SSO, dan Infrastruktur IT

> **Catatan:** Dokumen ini merupakan *curated institutional SOP knowledge base* untuk simulasi sistem **Agentic Campus UIN Sunan Gunung Djati Bandung**.

## Layanan Jaringan WiFi Kampus dan Koneksi SSO

PTIPD menyediakan akses internet nirkabel (**WiFi Kampus / SSO UIN SGD**) di area Kampus 1 (Jl. A.H. Nasution No. 105 Cibiru) dan Kampus 2 (Jl. Soekarno-Hatta), meliputi gedung fakultas, ruang kelas, perpustakaan pusat, dan area publik kampus. Koneksi ini terintegrasi dengan sistem **Single Sign-On (SSO)** agar mahasiswa dapat mengakses internet, jurnal digital, serta layanan internal kampus menggunakan satu identitas terpadu.

## Cara Menyambungkan Perangkat ke WiFi SSO Kampus

Mahasiswa sering mengalami kebingungan ketika formulir autentikasi WiFi menampilkan tiga kolom isian atau gagal tersambung menggunakan email `@student.uinsgd.ac.id`. Ikuti langkah standar berikut:

1. Aktifkan WiFi pada laptop atau ponsel, lalu pilih SSID resmi kampus (seperti `UIN-SGD-SSO` atau `UIN-Hotspot`).
2. Jika perangkat menggunakan autentikasi **WPA2/WPA3 Enterprise** (muncul 3 kolom konfigurasi):
   - **Metode EAP:** pilih `PEAP` (atau `TTLS` jika diinstruksikan pada panduan terbaru).
   - **Identity / Username:** masukkan **NIM** (bukan alamat email lengkap dengan `@student.uinsgd.ac.id`, kecuali secara eksplisit diminta kolom domain).
   - **Password:** masukkan kata sandi akun SSO/SALAM aktif.
   - **CA Certificate:** pilih *Do not validate / Gunakan sertifikat sistem* bila perangkat meminta validasi sertifikat lokal.
3. Jika perangkat menggunakan **Captive Portal** (halaman login browser): buka alamat non-HTTPS atau portal login otomatis, lalu masukkan NIM dan kata sandi SSO.
4. Batas perangkat aktif bersamaan per akun mahasiswa maksimal **2 perangkat** (misalnya 1 laptop dan 1 ponsel). Jika perangkat ketiga gagal masuk, putuskan sesi dari salah satu perangkat sebelumnya.

## Aktivasi, Sinkronisasi, dan Reset Akun SSO

Akun SSO mahasiswa baru diaktifkan secara otomatis setelah proses registrasi ulang dan penerbitan NIM selesai.

1. Jika akun SSO tidak dikenali saat login WiFi atau portal kampus, pastikan mahasiswa berstatus **Aktif** pada semester berjalan (tidak berstatus non-aktif/cuti tanpa izin).
2. Coba lakukan pembaruan kata sandi melalui portal akun SSO/SALAM agar kredensial tersinkronisasi ke server autentikasi RADIUS/LDAP (tunggu **15–30 menit** setelah penggantian sandi).
3. Apabila aktivasi atau sinkronisasi tetap gagal, ajukan permohonan aktivasi akun SSO ke loket PTIPD dengan **syarat berkas:** KTM asli/digital, NIM, tangkapan layar pesan error, serta alamat MAC (*MAC address*) perangkat jika diperlukan diagnosis.
4. **Estimasi SLA aktivasi/reset SSO:** Maksimal **1 hari kerja** (layanan loket langsung rata-rata 30–60 menit).

## Pelaporan Gangguan Jaringan WiFi, Area Blank Spot, dan Server Down

Untuk keluhan jaringan sering putus (misalnya di ruang baca perpustakaan atau gedung fakultas), sinyal lemah/tidak merata, kecepatan sangat lambat (*lag*), atau server kampus *down* di jam sibuk:

1. Catat informasi lokasi spesifik (**Kampus 1/Kampus 2, nama gedung, lantai, nomor ruangan**), nama SSID WiFi, waktu kejadian, serta jenis perangkat yang digunakan.
2. Lakukan uji sederhana: lupakan jaringan (*Forget Network*) dan sambungkan ulang untuk memastikan gangguan bukan berasal dari *cache* IP lokal perangkat.
3. Kirimkan tiket pelaporan gangguan ke **Helpdesk Jaringan PTIPD** melalui portal pengaduan/email resmi atau lapor langsung ke ruang operasional jaringan PTIPD.
4. Untuk gangguan koneksi yang menghambat ujian daring massal atau akses jurnal perpustakaan, sertakan penanda prioritas **Mendesak (Urgent)** agar teknisi lapangan segera melakukan inspeksi *Access Point* (AP) dan *bandwidth*.

## Standar Waktu Penanganan (SLA) Gangguan Infrastruktur IT

- **Gangguan Server Utama / Down Massal (Prioritas Kritis):** Respon awal maksimal **1 jam**, target pemulihan **4–12 jam**.
- **Gangguan Access Point WiFi / Putus di Ruangan Spesifik (Prioritas Tinggi):** Inspeksi teknisi dan perbaikan maksimal **1–2 hari kerja**.
- **Usulan Perluasan Jangkauan WiFi / Area Blank Spot (Prioritas Normal):** Evaluasi survei sinyal dan penjadwalan penambahan perangkat masuk agenda evaluasi berkala (**5–14 hari kerja** untuk laporan hasil survei).

## Unit Penanggung Jawab dan Kontak Layanan

- **Unit Pelaksana:** Pusat Teknologi Informasi dan Pangkalan Data (**PTIPD**) UIN SGD Bandung — Divisi Jaringan & Infrastruktur IT.
- **Lokasi & Jam Layanan:** Gedung PTIPD Kampus 1 Cibiru, Senin–Jumat pukul 08.00–15.00 WIB; Email: `network-ptipd@uinsgd.ac.id`.
