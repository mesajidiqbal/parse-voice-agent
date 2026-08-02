"""Centralized application settings via pydantic-settings.

All environment variables are read once at import time. Use the module-level
``settings`` singleton everywhere::

    from voice_agent.core.config import settings
"""

from __future__ import annotations

import datetime as dt

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LLM_PROVIDERS = {"google", "openai"}
_STT_PROVIDERS = {"deepgram", "sarvam"}
_TTS_PROVIDERS = {"deepgram", "sarvam"}
_LOG_FORMATS = {"console", "json"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Provider API keys (never logged raw; SecretStr repr is masked) ------
    google_api_key: SecretStr = SecretStr("")
    deepgram_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    sarvam_api_key: SecretStr = SecretStr("")

    # --- LLM -------------------------------------------------------------
    # llm_provider picks the active service; the model fields below are
    # per-provider, exactly like stt/tts, because a model name is only valid
    # for the provider it belongs to — one shared field would send a Gemini
    # model id to OpenAI the moment the provider flipped (CP4 review item 5).
    llm_provider: str = "google"  # "google" (default) or "openai"
    # CP4 boot smoke (2026-08-01): AI Studio answers generateContent for
    # gemini-2.5-flash with 404 "no longer available to new users", so the
    # planned default was dead on this key. Flash tier, not Pro, is the
    # latency choice.
    #
    # CP5 (2026-08-01): the default is the model the evidence covers.
    # gemini-3.5-flash-lite is the only id that has run the full live T1-T7
    # suite end to end on this key AND has a free-tier per-day allowance big
    # enough to do it again — gemini-3.6-flash exhausted its 20-request daily
    # cap partway through the first live run. Switching up is a one-line
    # config change (LLM_MODEL), documented in ADR §2; its live behaviour on
    # these scenarios is unmeasured, so it is not the default.
    llm_model: str = "gemini-3.5-flash-lite"  # Google/Gemini model
    openai_llm_model: str = "gpt-4.1"  # OpenAILLMService's own 1.6 default

    # --- STT / TTS ---------------------------------------------------------
    # stt_provider/tts_provider pick the active service; the model/voice
    # fields below are per-provider so switching providers doesn't lose the
    # other provider's tuned defaults. Deepgram is the default/evaluated stack.
    stt_provider: str = "deepgram"  # "deepgram" (default) or "sarvam"
    tts_provider: str = "deepgram"  # "deepgram" (default) or "sarvam"
    stt_model: str = "nova-3"  # Deepgram STT model
    tts_voice: str = "aura-2-helena-en"  # Deepgram aura-2 English voice id
    sarvam_stt_model: str = "saaras:v3"  # SarvamSTTService default model
    sarvam_tts_voice: str = "anushka"  # SarvamTTSService default speaker (bulbul:v2)

    # --- Restaurant profile selection --------------------------------------
    restaurant_profile: str = "luma_bistro"  # dict-lookup key in voice_agent.restaurant

    # --- Reservation API -----------------------------------------------------
    reservation_api_base_url: str = "http://localhost:8000"

    # --- Date resolution -----------------------------------------------------
    reference_today: dt.date = dt.date(2026, 8, 13)  # anchors relative-date resolution

    # --- Logging -------------------------------------------------------------
    log_level: str = "INFO"
    log_format: str = "console"  # "console" (pretty, local) or "json" (deploy)

    # --- Timeouts --------------------------------------------------------------
    idle_timeout_secs: float = 8.0
    api_timeout_secs: float = 5.0

    @model_validator(mode="after")
    def _validate_choices(self) -> Settings:
        if self.llm_provider not in _LLM_PROVIDERS:
            raise ValueError(
                f"llm_provider must be one of {sorted(_LLM_PROVIDERS)}, got {self.llm_provider!r}"
            )
        if self.stt_provider not in _STT_PROVIDERS:
            raise ValueError(
                f"stt_provider must be one of {sorted(_STT_PROVIDERS)}, got {self.stt_provider!r}"
            )
        if self.tts_provider not in _TTS_PROVIDERS:
            raise ValueError(
                f"tts_provider must be one of {sorted(_TTS_PROVIDERS)}, got {self.tts_provider!r}"
            )
        if self.log_format not in _LOG_FORMATS:
            raise ValueError(
                f"log_format must be one of {sorted(_LOG_FORMATS)}, got {self.log_format!r}"
            )
        return self


settings = Settings()
