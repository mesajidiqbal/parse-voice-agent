"""Shared pytest fixtures.

Required env vars are set BEFORE anything under ``voice_agent`` is imported,
so ``pydantic-settings`` reads them when the module-level ``Settings()``
singleton is constructed (env-override-before-import pattern).

The reservation-API integration tests load the REAL starter mock app
in-process (not a hand-rolled stub) via ``importlib.util.spec_from_file_location``
and serve it to ``ReservationApiClient`` through ``httpx.ASGITransport`` — no
network socket involved, but the exact contract code under test.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import ModuleType

os.environ.setdefault("GOOGLE_API_KEY", "test-google-key")
os.environ.setdefault("DEEPGRAM_API_KEY", "test-deepgram-key")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("SARVAM_API_KEY", "test-sarvam-key")
os.environ.setdefault("RESERVATION_API_BASE_URL", "http://test")
os.environ.setdefault("REFERENCE_TODAY", "2026-08-13")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("LOG_FORMAT", "console")

import httpx
import pytest

from voice_agent.reservations.client import ReservationApiClient

# Default: the starter is a sibling of this repo's root
# (<repo>/../parse_voice_assessment_starter/app.py). Override with the
# MOCK_API_APP_PATH env var when the starter lives somewhere else.
_DEFAULT_MOCK_APP_PATH = (
    Path(__file__).resolve().parents[2] / "parse_voice_assessment_starter" / "app.py"
)
_MOCK_APP_PATH = (
    Path(os.environ["MOCK_API_APP_PATH"])
    if "MOCK_API_APP_PATH" in os.environ
    else _DEFAULT_MOCK_APP_PATH
)

if not _MOCK_APP_PATH.is_file():
    # Fail collection immediately with a clear, actionable message rather than
    # letting every test using the mock_app/api_client fixtures fail one by
    # one with an opaque spec-loader error.
    raise pytest.UsageError(
        f"Mock API starter app.py not found at {_MOCK_APP_PATH}. Set the "
        "MOCK_API_APP_PATH environment variable to the starter's app.py path, "
        "or place the starter repo as a sibling of this repo's root "
        "(<repo>/../parse_voice_assessment_starter/app.py)."
    )


def _load_mock_app() -> ModuleType:
    spec = importlib.util.spec_from_file_location("luma_mock_api", _MOCK_APP_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def mock_app() -> ModuleType:
    """The real starter mock API, imported once per test session."""
    return _load_mock_app()


@pytest.fixture
async def api_client(mock_app: ModuleType) -> AsyncIterator[ReservationApiClient]:
    """A ``ReservationApiClient`` wired to the in-process mock app, reset before and after."""
    transport = httpx.ASGITransport(app=mock_app.app)
    client = ReservationApiClient(base_url="http://test", transport=transport)
    await client.admin_reset()
    try:
        yield client
    finally:
        await client.admin_reset()
        await client.aclose()
