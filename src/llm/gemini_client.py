"""Wrapper Gemini API (SDK google-genai) dengan Rate Limiter, Retry Backoff, dan Telemetri.

Fitur utama:
- Membaca GEMINI_API_KEY dan GEMINI_MODEL dari file .env.
- generate_text(system_prompt, user_prompt, temperature=0.2)
- generate_json(system_prompt, user_prompt, schema_model, temperature=0.1)
  dengan response_mime_type="application/json" + validasi Pydantic v2 + fallback parsing aman.
- Rate limiter thread-safe (default 2.0 detik antar request dari `src/config.py`) dan
  exponential backoff retry (default maks 5x) khusus menangani 429 / RESOURCE_EXHAUSTED pada Free Tier.
- Telemetri lengkap: latency_ms, prompt_tokens, completion_tokens, total_tokens,
  dan estimated_cost_usd (catatan operasional aktual Rp 0 / Free Tier).
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    BASE_DIR,
    DEFAULT_GEMINI_MODEL,
    GEMINI_INPUT_COST_PER_1M_USD,
    GEMINI_MAX_RETRIES,
    GEMINI_MIN_INTERVAL_SEC,
    GEMINI_OUTPUT_COST_PER_1M_USD,
)

T = TypeVar("T", bound=BaseModel)


def _extract_json_payload(raw_text: str) -> str:
    """Fallback pembersih JSON jika model membungkus output dengan markdown fence atau teks ekstra."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("Respons JSON kosong dari Gemini API.")

    # Hapus markdown code fences ```json ... ```
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Jika sudah valid JSON langsung kembalikan
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # Fallback: ambil blok objek {...} atau array [...] terluar
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        candidate = text[start_obj : end_obj + 1]
        json.loads(candidate)
        return candidate

    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
        candidate = text[start_arr : end_arr + 1]
        json.loads(candidate)
        return candidate

    raise ValueError(f"Gagal mengekstrak JSON valid dari output model: {text[:240]}")


def _is_retryable_error(exc: Exception) -> bool:
    """Mengecek apakah exception merupakan rate-limit (429) atau error transien server."""
    msg = str(exc).lower()
    retry_signals = (
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "too many requests",
        "503",
        "500",
        "unavailable",
        "deadline exceeded",
        "timeout",
    )
    return any(sig in msg for sig in retry_signals)


def _parse_retry_delay_seconds(exc: Exception, default_delay: float) -> float:
    """Mengekstrak saran delay retry dari pesan error API bila tersedia."""
    match = re.search(r"retry\s*(?:in|after)?\s*([0-9]+(?:\.[0-9]+)?)\s*s", str(exc), re.IGNORECASE)
    if match:
        parsed = float(match.group(1))
        return min(max(parsed, 2.0), 60.0)
    return min(default_delay, 60.0)


class GeminiClient:
    """Singleton wrapper untuk Google Gemini API berbasis SDK `google-genai`."""

    _instance: GeminiClient | None = None
    _init_lock: threading.Lock = threading.Lock()
    _rate_lock: threading.Lock = threading.Lock()
    _last_request_ts: float = 0.0
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> GeminiClient:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        min_interval_sec: float = GEMINI_MIN_INTERVAL_SEC,
        max_retries: int = GEMINI_MAX_RETRIES,
    ) -> None:
        if self._initialized:
            return

        with self._init_lock:
            if self._initialized:
                return

            load_dotenv(BASE_DIR / ".env")
            self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
            if not self.api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY tidak ditemukan di environment atau file .env."
                )

            self.model_name = (
                model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
            )
            self.min_interval_sec = float(min_interval_sec)
            self.max_retries = int(max_retries)

            from google import genai

            self._client = genai.Client(api_key=self.api_key)
            self._initialized = True

    def configure_rate_limit(
        self, min_interval_sec: float | None = None, max_retries: int | None = None
    ) -> None:
        """Memperbarui interval rate limiter & batas retry saat runtime."""
        if min_interval_sec is not None:
            self.min_interval_sec = float(min_interval_sec)
        if max_retries is not None:
            self.max_retries = int(max_retries)

    @classmethod
    def get_instance(cls) -> GeminiClient:
        """Mengembalikan instance singleton GeminiClient."""
        return cls()

    @classmethod
    def reset_instance(cls) -> None:
        """Mereset singleton (khusus keperluan pengujian)."""
        with cls._init_lock:
            cls._instance = None
            cls._initialized = False

    def _wait_for_rate_limit(self) -> None:
        """Menjaga interval minimum antar request agar aman terhadap batas RPM Free Tier."""
        with self._rate_lock:
            now = time.perf_counter()
            elapsed = now - self._last_request_ts
            if self._last_request_ts > 0.0 and elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_request_ts = time.perf_counter()

    def _extract_telemetry(
        self, response: Any, latency_ms: float, attempts: int
    ) -> dict[str, Any]:
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens)
        )

        estimated_cost_usd = (
            (prompt_tokens / 1_000_000.0) * GEMINI_INPUT_COST_PER_1M_USD
            + (completion_tokens / 1_000_000.0) * GEMINI_OUTPUT_COST_PER_1M_USD
        )

        return {
            "model": self.model_name,
            "latency_ms": round(float(latency_ms), 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(estimated_cost_usd, 8),
            "actual_cost_note": "Rp 0 (Google AI Studio Free Tier)",
            "attempts": attempts,
        }

    def _call_with_retry(self, contents: str, config: Any) -> tuple[Any, float, int]:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._wait_for_rate_limit()
            t0 = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return response, latency_ms, attempt
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries and _is_retryable_error(exc):
                    backoff = _parse_retry_delay_seconds(exc, default_delay=2.0 * (2 ** (attempt - 1)))
                    time.sleep(backoff)
                    continue
                raise

        raise RuntimeError(f"Gemini API gagal setelah {self.max_retries} percobaan: {last_exc}")

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1200,
    ) -> dict[str, Any]:
        """Menghasilkan teks respons dari Gemini API beserta metadata telemetri."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=float(temperature),
            max_output_tokens=int(max_output_tokens),
        )
        response, latency_ms, attempts = self._call_with_retry(user_prompt, config)
        text = str(getattr(response, "text", "") or "").strip()
        telemetry = self._extract_telemetry(response, latency_ms, attempts)
        return {"text": text, **telemetry}

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Type[T],
        temperature: float = 0.1,
        max_output_tokens: int = 800,
    ) -> dict[str, Any]:
        """Menghasilkan output JSON terstruktur tervalidasi Pydantic v2 dengan fallback aman."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=float(temperature),
            max_output_tokens=int(max_output_tokens),
            response_mime_type="application/json",
            response_schema=schema_model,
        )
        response, latency_ms, attempts = self._call_with_retry(user_prompt, config)
        raw_text = str(getattr(response, "text", "") or "").strip()
        telemetry = self._extract_telemetry(response, latency_ms, attempts)

        parsed_obj: T | None = None
        native_parsed = getattr(response, "parsed", None)
        if isinstance(native_parsed, schema_model):
            parsed_obj = native_parsed
        elif isinstance(native_parsed, dict):
            parsed_obj = schema_model.model_validate(native_parsed)
        else:
            # Fallback parsing aman untuk output JSON mentah atau dibungkus fence
            cleaned_json = _extract_json_payload(raw_text)
            parsed_obj = schema_model.model_validate_json(cleaned_json)

        return {"data": parsed_obj, "raw_text": raw_text, **telemetry}
