"""Provider dispatch: right class per setting, right model per provider, fail fast.

Every service is constructed for real with the dummy keys ``conftest`` sets.
That is deliberate: the point of the test is that these constructors are pure
(no socket opens until the pipeline starts), which is also what makes the boot
smoke safe to run without a caller.

Two things the CP4 review (item 5) turned from "nice" into "asserted": an
unknown provider name raises instead of silently building a different provider,
and each builder reads its own provider's model/voice field — there is no
config path on which a Gemini model id reaches OpenAI.
"""

from __future__ import annotations

import pytest
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService

from voice_agent.core.config import settings
from voice_agent.pipeline import providers

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("deepgram", DeepgramSTTService), ("sarvam", SarvamSTTService)],
)
def test_build_stt_dispatches_on_provider_name(provider: str, expected: type) -> None:
    assert isinstance(providers.build_stt(provider), expected)


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("google", GoogleLLMService), ("openai", OpenAILLMService)],
)
def test_build_llm_dispatches_on_provider_name(provider: str, expected: type) -> None:
    assert isinstance(providers.build_llm(provider), expected)


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("deepgram", DeepgramTTSService), ("sarvam", SarvamTTSService)],
)
def test_build_tts_dispatches_on_provider_name(provider: str, expected: type) -> None:
    assert isinstance(providers.build_tts(provider), expected)


def test_defaults_come_from_settings() -> None:
    assert isinstance(providers.build_stt(), DeepgramSTTService)
    assert isinstance(providers.build_llm(), GoogleLLMService)
    assert isinstance(providers.build_tts(), DeepgramTTSService)


def test_configured_models_reach_the_service_settings() -> None:
    assert providers.build_stt("deepgram")._settings.model == settings.stt_model
    assert providers.build_tts("deepgram")._settings.voice == settings.tts_voice
    assert providers.build_llm("google")._settings.model == settings.llm_model
    assert providers.build_stt("sarvam")._settings.model == settings.sarvam_stt_model
    assert providers.build_tts("sarvam")._settings.voice == settings.sarvam_tts_voice


def test_each_llm_provider_gets_its_own_model_never_the_other_ones() -> None:
    # The bug this pins down: one shared `llm_model` field meant flipping
    # `llm_provider` to openai sent a Gemini model id to OpenAI.
    google = providers.build_llm("google")._settings.model
    openai = providers.build_llm("openai")._settings.model

    assert google == settings.llm_model
    assert openai == settings.openai_llm_model
    assert google != openai
    assert "gemini" in google and "gemini" not in openai


@pytest.mark.parametrize(
    ("build", "kind"),
    [
        (providers.build_stt, "stt"),
        (providers.build_llm, "llm"),
        (providers.build_tts, "tts"),
    ],
)
def test_an_unknown_provider_raises_instead_of_building_a_different_one(build, kind: str) -> None:
    # One contract: fail fast. Config validation already rejects a typo'd env
    # var, so a fallback here could only ever swap the provider out from under
    # an explicit call — and it would build it with the other provider's model.
    with pytest.raises(ValueError, match=f"unknown {kind} provider"):
        build("definitely-not-a-provider")


def test_every_dispatch_key_is_a_valid_settings_choice() -> None:
    # The dicts and the config validator must not drift apart: a provider the
    # config accepts but the dict does not know would now raise at connect time.
    from voice_agent.core import config

    assert set(providers.STT_BUILDERS) == config._STT_PROVIDERS
    assert set(providers.LLM_BUILDERS) == config._LLM_PROVIDERS
    assert set(providers.TTS_BUILDERS) == config._TTS_PROVIDERS
