"""Integration tests: ReservationApiClient against the real in-process mock API.

Every test gets a fresh mock-API state via the ``api_client`` fixture
(``POST /admin/reset`` before and after).
"""

from __future__ import annotations

import time

import pytest

from voice_agent.reservations.client import ReservationApiClient
from voice_agent.reservations.schemas import (
    AlreadyCancelledError,
    HandoffRequest,
    NotFoundError,
    ReservationCreateRequest,
    ReservationUpdateRequest,
    SlotInvalidError,
    SlotUnavailableError,
)
from voice_agent.restaurant import normalize_phone

pytestmark = pytest.mark.integration

EXISTING_RESERVATION_ID = "res_existing_4821"
EXISTING_PHONE = "+13105550147"
EXISTING_CODE = "LUMA-4821"


# --- availability -------------------------------------------------------------


async def test_availability_available(api_client: ReservationApiClient) -> None:
    result = await api_client.check_availability(date="2026-08-14", time="17:30", party_size=2)
    assert result.available is True
    assert result.remaining_capacity == 8
    assert result.alternatives == []


async def test_availability_unavailable_returns_up_to_three_alternatives(
    api_client: ReservationApiClient,
) -> None:
    # 2026-08-14 18:30 has 0 remaining capacity.
    result = await api_client.check_availability(date="2026-08-14", time="18:30", party_size=1)
    assert result.available is False
    assert 1 <= len(result.alternatives) <= 3
    assert all(alt.time != "18:30" for alt in result.alternatives)
    assert all(alt.remaining_capacity >= 1 for alt in result.alternatives)


async def test_availability_invalid_slot_raises(api_client: ReservationApiClient) -> None:
    with pytest.raises(SlotInvalidError) as exc_info:
        await api_client.check_availability(date="2026-08-14", time="16:00", party_size=2)
    assert exc_info.value.date == "2026-08-14"
    assert exc_info.value.time == "16:00"


async def test_availability_503_then_retry_succeeds(
    api_client: ReservationApiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_request = api_client._client.request
    call_times: list[float] = []

    async def counting_request(method: str, url: str, **kwargs: object):
        call_times.append(time.monotonic())
        return await original_request(method, url, **kwargs)

    monkeypatch.setattr(api_client._client, "request", counting_request)

    started = time.monotonic()
    result = await api_client.check_availability(date="2026-08-16", time="18:00", party_size=2)
    elapsed = time.monotonic() - started

    assert len(call_times) == 2, "expected exactly one retry (two total requests)"
    assert elapsed >= 0.5, "retry_after_ms=500 from the 503 body must be honored via async sleep"
    assert result.available is True
    assert result.remaining_capacity == 4


# --- create + idempotency -----------------------------------------------------


async def test_create_reservation_idempotent_replay_same_key(
    api_client: ReservationApiClient,
) -> None:
    payload = ReservationCreateRequest(
        name="Jordan Lee",
        phone="+13105550199",
        date="2026-08-15",
        time="20:00",
        party_size=2,
        notes=None,
    )
    key = "test-idem-key-create-1"

    first = await api_client.create_reservation(payload, key)
    second = await api_client.create_reservation(payload, key)

    assert first.reservation_id == second.reservation_id
    assert first.confirmation_code == second.confirmation_code

    found = await api_client.search(phone="+13105550199")
    assert len(found.results) == 1
    assert found.results[0].reservation_id == first.reservation_id


async def test_create_reservation_409_with_alternatives(api_client: ReservationApiClient) -> None:
    payload = ReservationCreateRequest(
        name="Taylor Kim",
        phone="+14245550188",
        date="2026-08-14",
        time="18:30",  # 0 remaining capacity
        party_size=1,
        notes=None,
    )
    with pytest.raises(SlotUnavailableError) as exc_info:
        await api_client.create_reservation(payload, "test-idem-key-409")
    assert len(exc_info.value.alternatives) >= 1


# --- search --------------------------------------------------------------------


async def test_search_by_phone_normalizes_formatted_input(
    api_client: ReservationApiClient,
) -> None:
    normalized = normalize_phone("(310) 555-0147")
    assert normalized == EXISTING_PHONE
    result = await api_client.search(phone=normalized)
    assert len(result.results) == 1
    assert result.results[0].confirmation_code == EXISTING_CODE


async def test_search_by_confirmation_code_case_insensitive(
    api_client: ReservationApiClient,
) -> None:
    result = await api_client.search(confirmation_code=EXISTING_CODE.lower())
    assert len(result.results) == 1
    assert result.results[0].reservation_id == EXISTING_RESERVATION_ID


# --- update / cancel -----------------------------------------------------------


async def test_update_then_cancel_then_already_cancelled_then_not_found(
    api_client: ReservationApiClient,
) -> None:
    updated = await api_client.update_reservation(
        EXISTING_RESERVATION_ID, ReservationUpdateRequest(time="19:00")
    )
    assert updated.time == "19:00"
    assert updated.date == "2026-08-14"
    assert updated.party_size == 2

    cancelled = await api_client.cancel_reservation(EXISTING_RESERVATION_ID)
    assert cancelled.status == "cancelled"

    with pytest.raises(AlreadyCancelledError):
        await api_client.update_reservation(
            EXISTING_RESERVATION_ID, ReservationUpdateRequest(party_size=3)
        )

    with pytest.raises(NotFoundError):
        await api_client.update_reservation(
            "res_does_not_exist", ReservationUpdateRequest(time="19:00")
        )


async def test_cancel_is_idempotent(api_client: ReservationApiClient) -> None:
    first = await api_client.cancel_reservation(EXISTING_RESERVATION_ID)
    second = await api_client.cancel_reservation(EXISTING_RESERVATION_ID)
    assert first.reservation_id == second.reservation_id
    assert first.status == second.status == "cancelled"


async def test_cancel_not_found(api_client: ReservationApiClient) -> None:
    with pytest.raises(NotFoundError):
        await api_client.cancel_reservation("res_does_not_exist")


# --- handoff --------------------------------------------------------------------


async def test_submit_handoff(api_client: ReservationApiClient) -> None:
    response = await api_client.submit_handoff(
        HandoffRequest(
            reason="party_size_exceeds_max",
            customer_phone="+13105550199",
            conversation_summary="Caller wants a table for 12; needs a human to arrange.",
        )
    )
    assert response.status == "queued"
    assert response.handoff_id.startswith("handoff_")


# --- 422 INVALID_SLOT on writes (graceful outcome, not a crash) -----------------


async def test_create_invalid_slot_raises_typed_error(api_client: ReservationApiClient) -> None:
    with pytest.raises(SlotInvalidError) as exc_info:
        await api_client.create_reservation(
            ReservationCreateRequest(
                name="Jordan Lee",
                phone=normalize_phone("310-555-0199"),
                date="2026-09-01",
                time="18:00",
                party_size=2,
            ),
            idempotency_key="test-invalid-slot-create",
        )
    assert exc_info.value.date == "2026-09-01"


async def test_update_invalid_slot_raises_typed_error(api_client: ReservationApiClient) -> None:
    with pytest.raises(SlotInvalidError):
        await api_client.update_reservation(
            EXISTING_RESERVATION_ID, ReservationUpdateRequest(time="16:00")
        )
