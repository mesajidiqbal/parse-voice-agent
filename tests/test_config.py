"""Settings loading: the provider contract is enforced where it is cheapest.

CP4 review item 5 asked for one contract instead of two. This is its first
half: a provider name outside the known set is refused when settings load, so a
typo in ``.env`` fails at import with the list of valid names rather than at
connect time, and never reaches
:mod:`voice_agent.pipeline.providers` at all. The second half — that a name the
config would have accepted still cannot silently build a different provider —
lives in ``test_pipeline_providers``.

``Settings`` is constructed directly here rather than through the module-level
singleton: the singleton is built once at import and mutating the process
environment afterwards would not rebuild it.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from voice_agent.core.config import Settings, settings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("field", "valid"),
    [
        ("llm_provider", ("google", "openai")),
        ("stt_provider", ("deepgram", "sarvam")),
        ("tts_provider", ("deepgram", "sarvam")),
    ],
)
def test_every_documented_provider_name_loads(field: str, valid: tuple[str, ...]) -> None:
    for name in valid:
        assert getattr(Settings(**{field: name}), field) == name


@pytest.mark.parametrize("field", ["llm_provider", "stt_provider", "tts_provider", "log_format"])
def test_an_unknown_choice_is_refused_at_load_time(field: str) -> None:
    with pytest.raises(ValidationError, match=f"{field} must be one of"):
        Settings(**{field: "definitely-not-a-provider"})


def test_each_provider_has_its_own_model_field() -> None:
    # No shared model/voice field across providers: switching a provider must
    # never carry another provider's model id with it.
    loaded = Settings()
    assert loaded.llm_model != loaded.openai_llm_model
    assert loaded.stt_model != loaded.sarvam_stt_model
    assert loaded.tts_voice != loaded.sarvam_tts_voice


def test_the_connect_time_warm_up_is_on_by_default_and_can_be_turned_off() -> None:
    # Default on: the warm-up is what keeps the caller's first real turn off the
    # cold path now that the greeting no longer pays that cost. Off is for a key
    # whose per-day request cap is the binding constraint, so the switch has to
    # exist and has to be a plain boolean env var.
    assert Settings().llm_warm_start is True
    assert Settings(llm_warm_start=False).llm_warm_start is False


def test_the_singleton_is_the_configuration_the_agent_actually_runs() -> None:
    # conftest sets the test environment before voice_agent is imported; if that
    # ordering ever broke, every provider test would be exercising defaults.
    assert settings.reservation_api_base_url == "http://test"
    assert settings.llm_provider in {"google", "openai"}
