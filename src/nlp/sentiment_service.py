"""Layanan inferensi sentimen IndoBERT-v2 terkalibrasi (Singleton).

Menyediakan class `SentimentAnalyzer` yang memuat model `models/indobert_sentimen_v2/`
dan parameter kalibrasi `calibration.json` secara singleton, mendukung inferensi
tunggal (`predict_one`) dan batch (`predict_batch`), serta melakukan enrichment
metadata domain UIN SGD Bandung (aspek_layanan, unit_tujuan, dimensi_servqual)
dan penentuan rekomendasi tindakan.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    CALIBRATION_PATH,
    CONFIDENCE_THRESHOLD,
    ID2LABEL,
    LABELS,
    MAX_LEN,
    MODEL_DIR,
)
from src.nlp.data_audit import enrich_text_metadata


def determine_action_recommendation(
    sentimen: str,
    confidence_calibrated: float,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> str:
    """Menentukan rekomendasi tindakan berdasarkan sentimen dan confidence terkalibrasi.

    Aturan:
    - TINJAU_MANUAL jika confidence_calibrated < 0.75
    - PERLU_DITINDAK jika sentimen == 'negatif'
    - NORMAL selain itu
    """
    if confidence_calibrated < threshold:
        return "TINJAU_MANUAL"
    if sentimen == "negatif":
        return "PERLU_DITINDAK"
    return "NORMAL"


class SentimentAnalyzer:
    """Singleton inference service untuk model IndoBERT-v2 terkalibrasi."""

    _instance: SentimentAnalyzer | None = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> SentimentAnalyzer:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_dir: Path | str = MODEL_DIR,
        calibration_path: Path | str = CALIBRATION_PATH,
        device: str | None = None,
    ) -> None:
        if self._initialized:
            return

        with self._lock:
            if self._initialized:
                return

            self.model_dir = Path(model_dir)
            self.calibration_path = Path(calibration_path)

            if not self.model_dir.exists():
                raise FileNotFoundError(
                    f"Direktori model tidak ditemukan: {self.model_dir}. "
                    "Jalankan src/nlp/train_indobert.py terlebih dahulu."
                )
            if not self.calibration_path.exists():
                raise FileNotFoundError(
                    f"File kalibrasi tidak ditemukan: {self.calibration_path}. "
                    "Jalankan src/nlp/train_indobert.py terlebih dahulu."
                )

            if device is None:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)

            with open(self.calibration_path, "r", encoding="utf-8") as f:
                cal_cfg = json.load(f)

            self.temperature: float = float(cal_cfg.get("temperature", 1.0))
            if self.temperature <= 0:
                raise ValueError(f"Nilai temperature harus > 0, ditemukan {self.temperature}")

            self.confidence_threshold: float = float(
                cal_cfg.get("confidence_threshold", CONFIDENCE_THRESHOLD)
            )
            self.labels: list[str] = list(cal_cfg.get("labels", LABELS))

            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_dir)
            )
            if hasattr(self.model, "use_kernels"):
                self.model.use_kernels = False
            self.model.to(self.device)
            self.model.eval()

            self._initialized = True

    @classmethod
    def get_instance(cls) -> SentimentAnalyzer:
        """Mengembalikan instance singleton SentimentAnalyzer."""
        return cls()

    @classmethod
    def reset_instance(cls) -> None:
        """Mereset singleton (khusus keperluan pengujian)."""
        with cls._lock:
            cls._instance = None
            cls._initialized = False

    def _build_prediction_dict(
        self,
        text: str,
        raw_probs: np.ndarray,
        cal_probs: np.ndarray,
        latency_ms: float,
    ) -> dict[str, Any]:
        pred_idx = int(np.argmax(cal_probs))
        sentimen = ID2LABEL.get(pred_idx, self.labels[pred_idx])
        confidence_raw = float(np.max(raw_probs))
        confidence_calibrated = float(np.max(cal_probs))

        probabilities = {
            self.labels[i]: round(float(cal_probs[i]), 6)
            for i in range(len(self.labels))
        }
        metadata = enrich_text_metadata(text)
        rekomendasi = determine_action_recommendation(
            sentimen=sentimen,
            confidence_calibrated=confidence_calibrated,
            threshold=self.confidence_threshold,
        )

        return {
            "sentimen": sentimen,
            "confidence_raw": round(confidence_raw, 6),
            "confidence_calibrated": round(confidence_calibrated, 6),
            "probabilities": probabilities,
            "aspek_layanan": metadata["aspek_layanan"],
            "unit_tujuan": metadata["unit_tujuan"],
            "dimensi_servqual": metadata["dimensi_servqual"],
            "rekomendasi_tindakan": rekomendasi,
            "latency_ms": round(float(latency_ms), 3),
        }

    def _forward_logits(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.inference_mode():
            outputs = self.model(**encoded)
            logits = outputs.logits.detach().cpu().numpy().astype(np.float64)
        return logits

    def predict_one(self, text: str) -> dict[str, Any]:
        """Menjalankan inferensi sentimen & enrichment untuk satu teks."""
        clean_text = str(text or "").strip()
        t0 = time.perf_counter()
        logits = self._forward_logits([clean_text])
        raw_probs = softmax(logits, axis=1)[0]
        cal_probs = softmax(logits / self.temperature, axis=1)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return self._build_prediction_dict(
            text=clean_text,
            raw_probs=raw_probs,
            cal_probs=cal_probs,
            latency_ms=elapsed_ms,
        )

    def predict_batch(
        self, texts: list[str], batch_size: int = 16
    ) -> list[dict[str, Any]]:
        """Menjalankan inferensi sentimen & enrichment secara batch."""
        if not texts:
            return []

        results: list[dict[str, Any]] = []
        cleaned_texts = [str(t or "").strip() for t in texts]

        for start in range(0, len(cleaned_texts), batch_size):
            chunk = cleaned_texts[start : start + batch_size]
            t0 = time.perf_counter()
            logits = self._forward_logits(chunk)
            raw_probs_batch = softmax(logits, axis=1)
            cal_probs_batch = softmax(logits / self.temperature, axis=1)
            chunk_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = chunk_elapsed_ms / len(chunk)

            for text_item, raw_p, cal_p in zip(chunk, raw_probs_batch, cal_probs_batch):
                results.append(
                    self._build_prediction_dict(
                        text=text_item,
                        raw_probs=raw_p,
                        cal_probs=cal_p,
                        latency_ms=per_item_ms,
                    )
                )

        return results


def _run_unit_test() -> None:
    """Unit test singkat SentimentAnalyzer pada 5 contoh kalimat domain UIN SGD Bandung."""
    sample_texts = [
        "SALAM error terus dari pagi pas mau isi KRS, loading lama banget dan sering timeout.",
        "Petugas perpustakaan sangat ramah dan cepat membantu mencarikan buku referensi skripsi.",
        "Besok saya ada jadwal tes TOAFL di gedung LC jam 9 pagi.",
        "E-Knows kadang lancar kadang lemot saat deadline pengumpulan tugas, ya lumayan lah.",
        "Wifi kampus di gedung kuliah sering putus dan AC ruangan mati sehingga panas sekali.",
    ]

    required_keys = {
        "sentimen",
        "confidence_raw",
        "confidence_calibrated",
        "probabilities",
        "aspek_layanan",
        "unit_tujuan",
        "dimensi_servqual",
        "rekomendasi_tindakan",
        "latency_ms",
    }

    analyzer_a = SentimentAnalyzer()
    analyzer_b = SentimentAnalyzer.get_instance()
    assert analyzer_a is analyzer_b, "SentimentAnalyzer harus bersifat singleton!"

    print(
        f"[TEST] Singleton OK | Device: {analyzer_a.device} | "
        f"Temperature T={analyzer_a.temperature:.4f} | "
        f"Threshold={analyzer_a.confidence_threshold}"
    )

    # 1. Uji predict_one
    print("\n--- Uji predict_one (5 contoh kalimat) ---")
    single_results = []
    for idx, text in enumerate(sample_texts, start=1):
        res = analyzer_a.predict_one(text)
        assert required_keys.issubset(res.keys()), f"Key kurang: {required_keys - set(res.keys())}"
        assert res["sentimen"] in LABELS
        assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-3
        assert res["latency_ms"] >= 0.0
        single_results.append(res)
        print(f"[{idx}] Teks: {text}")
        print(
            f"    -> sentimen={res['sentimen']} | conf_raw={res['confidence_raw']:.4f} | "
            f"conf_cal={res['confidence_calibrated']:.4f} | aksi={res['rekomendasi_tindakan']} | "
            f"latency={res['latency_ms']:.2f} ms"
        )
        print(
            f"    -> aspek={res['aspek_layanan']} | unit={res['unit_tujuan']} | "
            f"servqual={res['dimensi_servqual']}"
        )
        print(f"    -> probs={res['probabilities']}")

    # Pastikan pertanyaan informasi/prosedur (mis. jadwal tes di gedung LC) terpetakan ke Assurance
    assert single_results[2]["dimensi_servqual"] == "Assurance", (
        f"Ekspektasi Assurance untuk kalimat jadwal tes LC, didapat {single_results[2]['dimensi_servqual']}"
    )
    procedural_check = analyzer_a.predict_one(
        "Bagaimana cara daftar dan apa syarat prosedur mengurus bebas pustaka di ruang perpustakaan?"
    )
    assert procedural_check["dimensi_servqual"] == "Assurance", (
        f"Ekspektasi Assurance untuk pertanyaan prosedur, didapat {procedural_check['dimensi_servqual']}"
    )

    # 2. Uji predict_batch dan verifikasi konsistensi dengan predict_one
    print("\n--- Uji predict_batch (konsistensi dengan predict_one) ---")
    batch_results = analyzer_a.predict_batch(sample_texts, batch_size=3)
    assert len(batch_results) == len(sample_texts)
    for idx, (r1, rb) in enumerate(zip(single_results, batch_results), start=1):
        assert r1["sentimen"] == rb["sentimen"], f"Mismatch sentimen pada item {idx}"
        assert abs(r1["confidence_calibrated"] - rb["confidence_calibrated"]) < 1e-4, (
            f"Mismatch confidence pada item {idx}: {r1['confidence_calibrated']} vs {rb['confidence_calibrated']}"
        )
        assert r1["rekomendasi_tindakan"] == rb["rekomendasi_tindakan"]
    print(
        f"[PASS] Semua 5 unit test predict_one & predict_batch lulus tanpa error! "
        f"(avg batch latency/item: {np.mean([r['latency_ms'] for r in batch_results]):.2f} ms)"
    )


if __name__ == "__main__":
    _run_unit_test()
