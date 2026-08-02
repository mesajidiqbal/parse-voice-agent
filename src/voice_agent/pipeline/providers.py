"""Provider dispatch: settings -> constructed Pipecat services (ADR §2).

One flat dict per service type, provider name -> zero-argument builder. Adding
a provider is a dict entry plus a config field; there are no factory classes,
no registries and no plugin system.

**One contract for a bad provider name: fail fast** (CP4 review item 5). The
config validator already rejects any name outside ``_LLM_PROVIDERS`` /
``_STT_PROVIDERS`` / ``_TTS_PROVIDERS`` at import time, so a "warn and fall
back to the default" branch here could never fire for a typo'd env var — it was
reachable only from an explicit ``build_llm("typo")`` call, where silently
handing back a different provider is worse than an exception. Falling back
across providers is worse still: the model/voice ids are per-provider, so the
fallback service would be constructed with an id that belongs to the service
that was asked for. Every provider name is now resolved or raises
:class:`ValueError`, and each builder reads its own provider's model/voice
field.

Every service is constructed with the Pipecat 1.6 ``Service.Settings(...)``
form. The ``model=``/``voice=`` init kwargs still work in 1.6 but emit
deprecation warnings and are scheduled for removal in 2.0.

Construction is pure: none of these constructors performs network I/O (verified
against the installed 1.6.0 package). Sockets open when the pipeline starts, so
tests can build every service with dummy keys.
"""

from __future__ import annotations

from collections.abc import Callable

import structlog
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService

from voice_agent.core.config import settings

logger = structlog.get_logger(__name__)


# --- STT ----------------------------------------------------------------------


def _deepgram_stt() -> STTService:
    return DeepgramSTTService(
        api_key=settings.deepgram_api_key.get_secret_value(),
        settings=DeepgramSTTService.Settings(model=settings.stt_model),
    )


def _sarvam_stt() -> STTService:
    return SarvamSTTService(
        api_key=settings.sarvam_api_key.get_secret_value(),
        settings=SarvamSTTService.Settings(model=settings.sarvam_stt_model),
    )


# --- LLM ----------------------------------------------------------------------


def _google_llm() -> LLMService:
    return GoogleLLMService(
        api_key=settings.google_api_key.get_secret_value(),
        settings=GoogleLLMService.Settings(model=settings.llm_model),
    )


def _openai_llm() -> LLMService:
    return OpenAILLMService(
        api_key=settings.openai_api_key.get_secret_value(),
        settings=OpenAILLMService.Settings(model=settings.openai_llm_model),
    )


# --- TTS ----------------------------------------------------------------------


def _deepgram_tts() -> TTSService:
    return DeepgramTTSService(
        api_key=settings.deepgram_api_key.get_secret_value(),
        settings=DeepgramTTSService.Settings(voice=settings.tts_voice),
    )


def _sarvam_tts() -> TTSService:
    return SarvamTTSService(
        api_key=settings.sarvam_api_key.get_secret_value(),
        settings=SarvamTTSService.Settings(voice=settings.sarvam_tts_voice),
    )


STT_BUILDERS: dict[str, Callable[[], STTService]] = {
    "deepgram": _deepgram_stt,
    "sarvam": _sarvam_stt,
}

LLM_BUILDERS: dict[str, Callable[[], LLMService]] = {
    "google": _google_llm,
    "openai": _openai_llm,
}

TTS_BUILDERS: dict[str, Callable[[], TTSService]] = {
    "deepgram": _deepgram_tts,
    "sarvam": _sarvam_tts,
}


def _resolve[ServiceT](
    builders: dict[str, Callable[[], ServiceT]], name: str, kind: str
) -> ServiceT:
    """Build ``name``'s service, or raise. There is no cross-provider fallback."""
    builder = builders.get(name)
    if builder is None:
        raise ValueError(
            f"unknown {kind} provider {name!r}; known providers are {sorted(builders)}"
        )
    logger.info("PROVIDER_SELECTED", kind=kind, provider=name)
    return builder()


def build_stt(provider: str | None = None) -> STTService:
    """Construct the configured speech-to-text service."""
    return _resolve(STT_BUILDERS, provider or settings.stt_provider, "stt")


def build_llm(provider: str | None = None) -> LLMService:
    """Construct the configured LLM service (google/Gemini by default)."""
    return _resolve(LLM_BUILDERS, provider or settings.llm_provider, "llm")


def build_tts(provider: str | None = None) -> TTSService:
    """Construct the configured text-to-speech service."""
    return _resolve(TTS_BUILDERS, provider or settings.tts_provider, "tts")


__all__ = [
    "LLM_BUILDERS",
    "STT_BUILDERS",
    "TTS_BUILDERS",
    "build_llm",
    "build_stt",
    "build_tts",
]
