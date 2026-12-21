"""Audit dataset, enrichment metadata domain UIN SGD Bandung, dan stratified split.

Pipeline Fase 1:
1. Membaca data/raw/Dataset_UIN.csv (delimiter ';', encoding 'utf-8-sig').
2. Menghapus tepat 15 baris spam/noise berdasarkan ID terkurasi.
3. Mengoreksi label_manual pada tepat 5 ID terkurasi.
4. Menambahkan 3 kolom metadata domain UIN SGD Bandung:
   - aspek_layanan
   - unit_tujuan
   - dimensi_servqual
5. Menyimpan log audit ke data/processed/audit_log.json.
6. Melakukan stratified split 70% train / 15% val / 15% test (SEED=42) dengan
   validasi zero text overlap antar split.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

# Pastikan root proyek ada di sys.path agar bisa dijalankan langsung maupun sebagai modul
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    AUDIT_LOG_PATH,
    CLEAN_DATA_PATH,
    LABELS,
    RAW_DATA_PATH,
    SEED,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    ensure_directories,
)

# 15 ID spam/noise yang dihapus
SPAM_NOISE_IDS: list[int] = [
    312, 331, 394, 177, 59, 84, 205, 222, 231, 305, 322, 335, 379, 401, 411
]

# 5 ID koreksi label_manual
LABEL_CORRECTIONS: dict[int, str] = {
    195: "positif",
    307: "positif",
    162: "positif",
    141: "negatif",
    302: "negatif",
}

# Aturan kata kunci aspek_layanan & unit_tujuan domain UIN SGD Bandung.
# Sistem spesifik (SALAM/KRS/KHS/Portal/Siakad, E-Knows, Wifi/SSO, LC, Perpustakaan)
# diprioritaskan sebelum kata kunci web generik (login/captcha/pemuatan data/website)
# agar teks seperti "E-Knows gagal login" atau "daftar LC lewat website" tidak salah
# masuk ke Portal SALAM.
_ASPECT_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"\bsalam\b|\bkrs\b|\bkhs\b|portal|siakad", re.IGNORECASE),
        "Sistem Informasi (SALAM/Portal)",
        "PTIPD",
    ),
    (
        re.compile(r"e-?knows|kuis|materi|presensi|deadline|absen", re.IGNORECASE),
        "E-Learning (E-Knows)",
        "PTIPD",
    ),
    (
        re.compile(r"wifi|jaringan|\bsso\b|internet|server|sinyal", re.IGNORECASE),
        "Jaringan & Infrastruktur IT",
        "PTIPD",
    ),
    (
        re.compile(
            r"\blc\b|toefl|toafl|toefa|bahasa|kursus arab|kursus inggris",
            re.IGNORECASE,
        ),
        "Pusat Bahasa (LC)",
        "Pusat Bahasa (LC)",
    ),
    (
        re.compile(
            r"perpus|perpustakaan|buku|pustaka|katalog|kursi baca",
            re.IGNORECASE,
        ),
        "Perpustakaan",
        "UPT Perpustakaan",
    ),
    (
        re.compile(r"login|captcha|pemuatan data|website", re.IGNORECASE),
        "Sistem Informasi (SALAM/Portal)",
        "PTIPD",
    ),
    (
        re.compile(
            r"staf|admin|pelayanan|layanan|surat|transkrip|nilai|revisi|"
            r"cuti|wisuda|beasiswa|\bukt\b|legalisir|dosen|bimbingan|"
            r"kemahasiswaan|\bbak\b|pegawai|klinik",
            re.IGNORECASE,
        ),
        "Administrasi & Layanan Akademik",
        "BAK / Fakultas",
    ),
]

_DEFAULT_ASPECT: tuple[str, str] = ("Fasilitas & Lingkungan Kampus", "Bagian Umum")

# Aturan kata kunci dimensi SERVQUAL (dengan batas kata untuk mencegah substring false positive)
_SERVQUAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "Reliability",
        re.compile(
            r"\berror\w*|\beror\w*|\bdown\b|sinkron|\blancar\b|\bnge?bug\b|\bbug\b|"
            r"\bnge?hang\b|\bhang\b|\bnge?blank\b|\bblank\b|\bstabil\b|\bgagal\b|"
            r"\bgangguan\b|\bkendala\b|\brusak\b|\bmati\b|\bputus\b|time\s*out|"
            r"\blogout\b|tidak bisa diakses|ga bisa diakses|gabisa diakses|"
            r"tidak bisa di\s*klik|\bmaintenance\b|\bhilang\b|\bkosong\b|"
            r"berubah-ubah|salah ketik",
            re.IGNORECASE,
        ),
    ),
    (
        "Responsiveness",
        re.compile(
            r"\blama\b|\blambat\b|\blemot\b|\blag\b|\bcepat\b|\bcepet\b|\bantre\w*|"
            r"\brespon\w*|\bsigap\b|\bgercep\b|\btelat\b|\btunggu\b|\bnunggu\b|"
            r"\bloading\b|bolak-balik|\bribet\b|susah dihubungi|ngehubungin|"
            r"gak dibales|\bmepet\b|\bsimpel\b|\bgampang\b|\bmudah\b|\bfleksibel\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Empathy",
        re.compile(
            r"\bramah\w*|\bsombong\b|\badab\b|\betika\b|\bakhlak\b|"
            r"\bmembantu\b|\bterbantu\b|\bdibantu\b|\bbantu\b|\bbimbingan\b|"
            r"\bsabar\b|\bpeduli\b|\bsopan\b|\bsupport\b|\bmenyenangkan\b|"
            r"\bmenghargai\b|\bnolongin\b|\bterima\s*kasih\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Assurance",
        re.compile(
            r"\bprofesional\b|\bakurat\b|\bjelas\b|\binformasi\b|\binformatif\b|"
            r"\binfo\b|\baturan\b|\bperaturan\b|\bsop\b|\bprosedur\b|\btransparan\b|"
            r"\bpanduan\b|\balur\w*|\bteratur\b|\bterstruktur\b|\bkualitas\b|"
            r"\bqualitas\b|\bberkualitas\b|\bakreditas\w*|\bdiandalkan\b|\bamanah\b|"
            r"\bkeamanan\b|\btertib\b|\bunggulan\b|\bterbaik\b|\bunggul\b|"
            r"\bkompeten\b|\bberpendidikan\b|\bpengumuman\b|\bupdate\b|\bresmi\b|"
            r"\bmanagement\b|\bjadwal\w*|\bsyarat\w*|\bcara\b|\bdaftar\w*|\bmendaftar\w*|"
            r"\bpendaftaran\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Tangible",
        re.compile(
            r"\bruang\w*|\bwifi\w*|\bac\b|\bkursi\w*|\bparkir\w*|\bgedung\w*|"
            r"\bfasilitas\b|\bbersih\w*|\bnyaman\b|\bkotor\b|\bjorok\b|\bpanas\b|"
            r"\bdingin\b|\badem\b|\badhem\b|\bsejuk\b|\brindang\b|\bpohon\w*|"
            r"\bpepohonan\b|\bluas\b|\bsempit\b|\btoilet\b|kamar mandi|\bmushola\w*|"
            r"\bmasjid\w*|\bmesjid\w*|\btampilan\w*|\bmenu\w*|\brak\b|\bbuku\w*|"
            r"\bkomputer\w*|\baudio\w*|\bcolokan\b|\bloker\b|\blift\b|\bsampah\b|"
            r"\basri\b|\bindah\b|\brapi\b|\btenang\b|\bberisik\b|\bmacet\w*|"
            r"\bbangunan\w*|\blokasi\b|\bstrategis\b|\bsarana\b|\bprasarana\b|"
            r"\bkoleksi\b|\brekaman\b",
            re.IGNORECASE,
        ),
    ),
]

_ASPECT_FALLBACK_SERVQUAL: dict[str, str] = {
    "Sistem Informasi (SALAM/Portal)": "Reliability",
    "E-Learning (E-Knows)": "Reliability",
    "Jaringan & Infrastruktur IT": "Reliability",
    "Pusat Bahasa (LC)": "Assurance",
    "Perpustakaan": "Tangible",
    "Administrasi & Layanan Akademik": "Assurance",
    "Fasilitas & Lingkungan Kampus": "Tangible",
}


def detect_aspect_and_unit(text: str) -> tuple[str, str]:
    """Mendeteksi aspek_layanan dan unit_tujuan dari teks ulasan."""
    normalized = str(text or "")
    for pattern, aspect, unit in _ASPECT_RULES:
        if pattern.search(normalized):
            return aspect, unit
    return _DEFAULT_ASPECT


# Pola pertanyaan/pernyataan informasi atau prosedur -> diprioritaskan ke Assurance dibanding Tangible
_PROCEDURAL_INFO_PATTERN = re.compile(
    r"\b(jadwal\w*|syarat\w*|cara|daftar\w*|mendaftar\w*|pendaftaran|prosedur|alur\w*|info|informasi)\b",
    re.IGNORECASE,
)

# Keluhan fisik nyata pada fasilitas (tetap Tangible bila tidak kalah oleh dimensi lain)
_PHYSICAL_COMPLAINT_PATTERN = re.compile(
    r"\b(rusak|panas|mati|kotor|jorok|macet\w*|sampah|sempit|berisik|putus)\b",
    re.IGNORECASE,
)


def detect_servqual_dimension(text: str, aspect: str | None = None) -> str:
    """Mendeteksi dimensi SERVQUAL dominan dari teks ulasan."""
    normalized = str(text or "")
    scores: dict[str, int] = {}

    for dimension, pattern in _SERVQUAL_PATTERNS:
        scores[dimension] = len(pattern.findall(normalized))

    best_dim = max(scores, key=lambda d: scores[d])
    best_score = scores[best_dim]

    # Jika teks memuat indikator informasi/prosedur dan pemenangnya Tangible tanpa keluhan fisik nyata,
    # arahkan ke Assurance (mis. jadwal tes di gedung LC, cara pinjam buku di ruang baca).
    if (
        best_dim == "Tangible"
        and _PROCEDURAL_INFO_PATTERN.search(normalized)
        and not _PHYSICAL_COMPLAINT_PATTERN.search(normalized)
    ):
        return "Assurance"

    if best_score > 0:
        return best_dim

    if aspect is None:
        aspect, _ = detect_aspect_and_unit(normalized)
    return _ASPECT_FALLBACK_SERVQUAL.get(aspect, "Tangible")


def enrich_text_metadata(text: str) -> dict[str, str]:
    """Mengembalikan kamus metadata domain UIN SGD Bandung untuk satu teks."""
    aspect, unit = detect_aspect_and_unit(text)
    servqual = detect_servqual_dimension(text, aspect=aspect)
    return {
        "aspek_layanan": aspect,
        "unit_tujuan": unit,
        "dimensi_servqual": servqual,
    }


def _ordered_label_counts(series: Any) -> dict[str, int]:
    counts = series.value_counts().to_dict()
    return {label: int(counts.get(label, 0)) for label in LABELS}


def run_data_audit() -> dict[str, Any]:
    """Menjalankan seluruh pipeline audit, enrichment, dan stratified split."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    ensure_directories()

    # 1. Baca dataset mentah
    df_raw = pd.read_csv(RAW_DATA_PATH, sep=";", encoding="utf-8-sig")
    df_raw["id"] = df_raw["id"].astype(int)
    df_raw["teks"] = df_raw["teks"].astype(str).str.strip()
    df_raw["label_manual"] = df_raw["label_manual"].astype(str).str.strip().str.lower()

    total_awal = int(len(df_raw))
    distribusi_sebelum = _ordered_label_counts(df_raw["label_manual"])

    # 2. Validasi & hapus tepat 15 baris spam/noise
    missing_drop_ids = sorted(set(SPAM_NOISE_IDS) - set(df_raw["id"]))
    if missing_drop_ids:
        raise ValueError(f"ID spam/noise tidak ditemukan di dataset: {missing_drop_ids}")

    mask_spam = df_raw["id"].isin(SPAM_NOISE_IDS)
    jumlah_dihapus = int(mask_spam.sum())
    if jumlah_dihapus != 15:
        raise AssertionError(
            f"Jumlah baris dihapus harus tepat 15, ditemukan {jumlah_dihapus}"
        )

    df_clean = df_raw.loc[~mask_spam].copy().reset_index(drop=True)

    # 3. Validasi & koreksi tepat 5 label_manual
    missing_corr_ids = sorted(set(LABEL_CORRECTIONS.keys()) - set(df_clean["id"]))
    if missing_corr_ids:
        raise ValueError(
            f"ID koreksi label tidak ditemukan setelah penghapusan: {missing_corr_ids}"
        )

    correction_details: list[dict[str, Any]] = []
    for row_id, new_label in LABEL_CORRECTIONS.items():
        if new_label not in LABELS:
            raise ValueError(f"Label koreksi tidak valid untuk id={row_id}: {new_label}")
        idx_matches = df_clean.index[df_clean["id"] == row_id].tolist()
        if len(idx_matches) != 1:
            raise AssertionError(f"ID {row_id} harus unik, ditemukan {len(idx_matches)}")
        row_idx = idx_matches[0]
        old_label = str(df_clean.at[row_idx, "label_manual"])
        df_clean.at[row_idx, "label_manual"] = new_label
        correction_details.append(
            {
                "id": int(row_id),
                "label_sebelum": old_label,
                "label_sesudah": new_label,
                "teks": str(df_clean.at[row_idx, "teks"]),
            }
        )

    jumlah_dikoreksi = len(correction_details)
    if jumlah_dikoreksi != 5:
        raise AssertionError(
            f"Jumlah koreksi label harus tepat 5, ditemukan {jumlah_dikoreksi}"
        )

    total_akhir = int(len(df_clean))
    if total_akhir != 510:
        raise AssertionError(f"Total akhir harus tepat 510, ditemukan {total_akhir}")

    distribusi_sesudah = _ordered_label_counts(df_clean["label_manual"])

    # 4. Enrichment 3 kolom metadata domain UIN SGD Bandung
    enriched_records = [enrich_text_metadata(text) for text in df_clean["teks"]]
    df_clean["aspek_layanan"] = [rec["aspek_layanan"] for rec in enriched_records]
    df_clean["unit_tujuan"] = [rec["unit_tujuan"] for rec in enriched_records]
    df_clean["dimensi_servqual"] = [rec["dimensi_servqual"] for rec in enriched_records]

    # 5. Stratified split 70% train / 15% val / 15% test (SEED=42)
    train_df, temp_df = train_test_split(
        df_clean,
        test_size=0.30,
        stratify=df_clean["label_manual"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_manual"],
        random_state=SEED,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Validasi zero text overlap antar split (case-insensitive, whitespace-trimmed)
    def _norm_texts(frame: pd.DataFrame) -> set[str]:
        return set(frame["teks"].astype(str).str.strip().str.lower())

    train_texts = _norm_texts(train_df)
    val_texts = _norm_texts(val_df)
    test_texts = _norm_texts(test_df)

    overlap_train_val = train_texts & val_texts
    overlap_train_test = train_texts & test_texts
    overlap_val_test = val_texts & test_texts

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise AssertionError(
            "Terdeteksi text overlap antar split! "
            f"train-val={len(overlap_train_val)}, "
            f"train-test={len(overlap_train_test)}, "
            f"val-test={len(overlap_val_test)}"
        )

    assert len(train_df) + len(val_df) + len(test_df) == total_akhir

    # 6. Simpan artefak CSV
    df_clean.to_csv(CLEAN_DATA_PATH, index=False, encoding="utf-8-sig")
    train_df.to_csv(TRAIN_DATA_PATH, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_DATA_PATH, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_DATA_PATH, index=False, encoding="utf-8-sig")

    # 7. Simpan log audit JSON
    audit_log: dict[str, Any] = {
        "seed": SEED,
        "source_file": str(RAW_DATA_PATH.relative_to(_PROJECT_ROOT).as_posix()),
        "total_awal": total_awal,
        "jumlah_dihapus": jumlah_dihapus,
        "deleted_ids": SPAM_NOISE_IDS,
        "jumlah_dikoreksi": jumlah_dikoreksi,
        "corrected_records": correction_details,
        "total_akhir": total_akhir,
        "distribusi_kelas_sebelum": distribusi_sebelum,
        "distribusi_kelas_sesudah": distribusi_sesudah,
        "distribusi_aspek_layanan": {
            k: int(v) for k, v in df_clean["aspek_layanan"].value_counts().items()
        },
        "distribusi_unit_tujuan": {
            k: int(v) for k, v in df_clean["unit_tujuan"].value_counts().items()
        },
        "distribusi_dimensi_servqual": {
            k: int(v) for k, v in df_clean["dimensi_servqual"].value_counts().items()
        },
        "splits": {
            "train": {
                "count": int(len(train_df)),
                "ratio": round(len(train_df) / total_akhir, 4),
                "label_distribution": _ordered_label_counts(train_df["label_manual"]),
            },
            "val": {
                "count": int(len(val_df)),
                "ratio": round(len(val_df) / total_akhir, 4),
                "label_distribution": _ordered_label_counts(val_df["label_manual"]),
            },
            "test": {
                "count": int(len(test_df)),
                "ratio": round(len(test_df) / total_akhir, 4),
                "label_distribution": _ordered_label_counts(test_df["label_manual"]),
            },
            "zero_text_overlap_verified": True,
            "overlap_counts": {
                "train_val": len(overlap_train_val),
                "train_test": len(overlap_train_test),
                "val_test": len(overlap_val_test),
            },
        },
    }

    with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_log, f, indent=2, ensure_ascii=False)

    return audit_log


if __name__ == "__main__":
    log = run_data_audit()
    print("=== DATA AUDIT & ENRICHMENT SELESAI ===")
    print(f"Total awal      : {log['total_awal']}")
    print(f"Jumlah dihapus  : {log['jumlah_dihapus']}")
    print(f"Jumlah dikoreksi: {log['jumlah_dikoreksi']}")
    print(f"Total akhir     : {log['total_akhir']}")
    print(f"Distribusi sebelum: {log['distribusi_kelas_sebelum']}")
    print(f"Distribusi sesudah: {log['distribusi_kelas_sesudah']}")
    print("Distribusi aspek_layanan:")
    for aspect, cnt in log["distribusi_aspek_layanan"].items():
        print(f"  - {aspect}: {cnt}")
    print("Distribusi dimensi_servqual:")
    for dim, cnt in log["distribusi_dimensi_servqual"].items():
        print(f"  - {dim}: {cnt}")
    print(
        "Split sizes     : "
        f"train={log['splits']['train']['count']}, "
        f"val={log['splits']['val']['count']}, "
        f"test={log['splits']['test']['count']} "
        f"(zero_text_overlap={log['splits']['zero_text_overlap_verified']})"
    )
    print(f"Audit log saved : {AUDIT_LOG_PATH}")
