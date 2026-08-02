"""T1-T7 scripted as tool-call sequences against the real in-process mock API.

No LLM: each test plays the part of the model by calling handlers in order, and
plays the part of the caller by registering utterances on the session. Mock-API
state is reset around every test by the ``api_client`` fixture, so assertions
about "exactly one reservation exists" mean exactly that.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from voice_agent.conversation.state import SessionState, new_session
from voice_agent.conversation.tools import (
    ToolResult,
    ToolStatus,
    handle_cancel_reservation,
    handle_check_availability,
    handle_create_reservation,
    handle_find_reservation,
    handle_modify_reservation,
    handle_request_handoff,
)
from voice_agent.reservations.client import ReservationApiClient
from voice_agent.reservations.schemas import ReservationCreateRequest

pytestmark = pytest.mark.integration

EXISTING_CODE = "LUMA-4821"
EXISTING_PHONE = "+13105550147"
CALLER_PHONE_RAW = "310-555-0123"
CALLER_PHONE = "+13105550123"
FRIDAY = "2026-08-14"
SATURDAY = "2026-08-15"
SUNDAY = "2026-08-16"  # the mock API's scripted-503 date
MONDAY = "2026-08-17"  # closed


@pytest.fixture
def session() -> SessionState:
    return new_session()


def _create_args(**overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "name": "Jordan Lee",
        "phone": CALLER_PHONE_RAW,
        "date": FRIDAY,
        "time": "19:30",
        "party_size": 2,
    }
    args.update(overrides)
    return args


async def _count_reservations(client: ReservationApiClient, phone: str) -> int:
    found = await client.search(phone=phone)
    return len(found.results)


class _Always503Transport(httpx.AsyncBaseTransport):
    """Every request fails with a 503, so the client's single retry is exhausted."""

    def __init__(self) -> None:
        self.request_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.request_count += 1
        return httpx.Response(
            503, json={"detail": {"code": "TEMPORARY_UPSTREAM_FAILURE", "retry_after_ms": 10}}
        )


class _LostResponseTransport(httpx.AsyncBaseTransport):
    """Lets the first POST reach the server, then loses the response.

    This is the genuinely dangerous shape: the reservation *was* created but the
    client cannot know it. The same-key replay is what keeps it to one booking.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport, path: str = "/reservations") -> None:
        self._inner = inner
        self._path = path
        self.post_count = 0
        self.swallowed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        is_target = request.method == "POST" and request.url.path == self._path
        if is_target:
            self.post_count += 1
        if is_target and not self.swallowed:
            self.swallowed = True
            response = await self._inner.handle_async_request(request)
            await response.aread()
            raise httpx.TimeoutException(
                "response lost after the server applied it", request=request
            )
        return await self._inner.handle_async_request(request)


# --- T1: create happy path ------------------------------------------------------


async def test_t1_create_happy_path(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    args = _create_args()

    proposal = await handle_create_reservation(session, api_client, args)
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION
    readback = proposal.payload["readback"]
    assert readback["phone"] == CALLER_PHONE  # normalized before the readback
    assert (readback["date"], readback["time"], readback["party_size"]) == (FRIDAY, "19:30", 2)
    assert await _count_reservations(api_client, CALLER_PHONE) == 0, "nothing booked on a proposal"

    session.register_user_utterance("yes, that's right")
    booked = await handle_create_reservation(session, api_client, args)

    assert booked.status is ToolStatus.OK
    assert booked.payload["reservation"]["confirmation_code"].startswith("LUMA-")
    assert booked.payload["reservation"]["party_size"] == 2
    assert await _count_reservations(api_client, CALLER_PHONE) == 1


async def test_the_create_readback_leads_with_the_decision_critical_fields(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    """The readback the LLM is handed is the sentence it says, so its order matters.

    Delivery is judged on the date, the time and the party size, and a caller may
    answer as soon as the agent starts speaking — so those three go first and the
    name and the number follow. Putting the name and the number first is what the
    2026-08-02 caller cut into.
    """
    proposal = await handle_create_reservation(session, api_client, _create_args())

    keys = list(proposal.payload["readback"])
    assert keys[:3] == ["date", "time", "party_size"]
    assert keys.index("name") > keys.index("party_size")
    assert keys.index("phone") > keys.index("party_size")


async def test_create_is_not_executed_without_an_approval(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    args = _create_args()
    await handle_create_reservation(session, api_client, args)
    session.register_user_utterance("no, don't book it")

    declined = await handle_create_reservation(session, api_client, args)

    assert declined.status is ToolStatus.OK
    assert declined.payload["executed"] is False
    assert await _count_reservations(api_client, CALLER_PHONE) == 0


# --- T2: unavailable slot -> API alternatives -> new confirmation cycle ---------


async def test_t2_unavailable_then_alternative_needs_a_fresh_confirmation(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    # 2026-08-14 18:30 is seeded with 0 remaining capacity.
    availability = await handle_check_availability(
        session, api_client, {"date": FRIDAY, "time": "18:30", "party_size": 6}
    )
    assert availability.status is ToolStatus.UNAVAILABLE
    alternative_times = [alt["time"] for alt in availability.payload["alternatives"]]
    assert "19:30" in alternative_times, "alternatives must come from the API verbatim"

    at_1830 = _create_args(time="18:30", party_size=6)
    assert (
        await handle_create_reservation(session, api_client, at_1830)
    ).status is ToolStatus.NEEDS_CONFIRMATION
    session.register_user_utterance("yes")
    rejected = await handle_create_reservation(session, api_client, at_1830)
    assert rejected.status is ToolStatus.UNAVAILABLE
    assert [alt["time"] for alt in rejected.payload["alternatives"]]
    assert session.pending is None, "a failed booking must not leave a pending confirmation"

    # Picking the alternative starts a brand-new confirmation cycle: the earlier
    # "yes" was spent on the 18:30 attempt and cannot carry over.
    at_1930 = _create_args(time="19:30", party_size=6)
    reproposed = await handle_create_reservation(session, api_client, at_1930)
    assert reproposed.status is ToolStatus.NEEDS_CONFIRMATION
    assert await _count_reservations(api_client, CALLER_PHONE) == 0

    session.register_user_utterance("yeah go ahead")
    booked = await handle_create_reservation(session, api_client, at_1930)

    assert booked.status is ToolStatus.OK
    assert booked.payload["reservation"]["time"] == "19:30"
    assert booked.payload["reservation"]["party_size"] == 6
    assert await _count_reservations(api_client, CALLER_PHONE) == 1


# --- T3: interruption + correction --------------------------------------------


async def test_t3_interruption_and_correction_rebuild_the_confirmation(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    for_two = _create_args(date=SATURDAY, time="20:00", party_size=2)
    proposal = await handle_create_reservation(session, api_client, for_two)
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION

    # Caller barges in over the readback and corrects the party size.
    session.record_barge_in(reason="barge_in")
    session.register_user_utterance("actually make it four people")

    # Even replayed with the ORIGINAL arguments, nothing may execute.
    stale = await handle_create_reservation(session, api_client, for_two)
    assert stale.status is ToolStatus.NEEDS_CONFIRMATION
    assert await _count_reservations(api_client, CALLER_PHONE) == 0

    for_four = _create_args(date=SATURDAY, time="20:00", party_size=4)
    reproposed = await handle_create_reservation(session, api_client, for_four)
    assert reproposed.status is ToolStatus.NEEDS_CONFIRMATION
    # Collected data survived the interruption; only party size moved.
    assert session.draft.name == "Jordan Lee"
    assert session.draft.phone == CALLER_PHONE
    assert session.draft.date == SATURDAY
    assert session.draft.party_size == 4

    session.register_user_utterance("yes")
    booked = await handle_create_reservation(session, api_client, for_four)

    assert booked.status is ToolStatus.OK
    found = await api_client.search(phone=CALLER_PHONE)
    assert len(found.results) == 1
    assert found.results[0].party_size == 4


# --- T4: find -> modify -> confirm ---------------------------------------------


async def test_t4_find_then_modify_after_confirmation(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    found = await handle_find_reservation(session, api_client, {"confirmation_code": EXISTING_CODE})
    assert found.status is ToolStatus.OK
    assert found.payload["reservation"]["reservation_id"] == "res_existing_4821"
    assert "phone" not in found.payload["reservation"]  # masked-only in lookups

    changes = {"time": "19:30", "party_size": 4}
    proposal = await handle_modify_reservation(session, api_client, changes)
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION
    assert proposal.payload["readback"]["previously"]["time"] == "18:00"

    unchanged = await api_client.search(confirmation_code=EXISTING_CODE)
    assert unchanged.results[0].time == "18:00", "nothing patched before approval"

    session.register_user_utterance("yes please")
    applied = await handle_modify_reservation(session, api_client, changes)

    assert applied.status is ToolStatus.OK
    assert applied.payload["reservation"]["time"] == "19:30"
    assert applied.payload["reservation"]["party_size"] == 4
    persisted = await api_client.search(confirmation_code=EXISTING_CODE)
    assert (persisted.results[0].time, persisted.results[0].party_size) == ("19:30", 4)


async def test_modify_back_to_an_earlier_time_is_not_swallowed_by_the_cache(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    """A->B, B->C, then C->B must actually execute the third change.

    The executed-operation cache is keyed by target fingerprint, so the C->B
    request matches the entry cached for A->B. Unless each success retires the
    earlier entries for that reservation, the agent reports "already updated"
    and the booking silently stays at C.
    """
    await handle_find_reservation(session, api_client, {"confirmation_code": EXISTING_CODE})

    for step, target in enumerate(("19:30", "20:00", "19:30")):
        changes = {"time": target}
        proposal = await handle_modify_reservation(session, api_client, changes)
        assert proposal.status is ToolStatus.NEEDS_CONFIRMATION, f"step {step} ({target})"
        session.register_user_utterance("yes")
        applied = await handle_modify_reservation(session, api_client, changes)
        assert applied.status is ToolStatus.OK, f"step {step} ({target}): {applied.message}"
        assert applied.payload["reservation"]["time"] == target

    persisted = await api_client.search(confirmation_code=EXISTING_CODE)
    assert persisted.results[0].time == "19:30", "the last change must be the one that stuck"


class _LostPatchResponseTransport(httpx.AsyncBaseTransport):
    """Lets the first PATCH reach the server, then loses the response.

    PATCH carries no idempotency key, so a blind retry is not safe the way a
    create replay is. This is the shape the GET-and-compare reconciliation
    exists for: the change happened, the client cannot know it.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.swallowed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH" and not self.swallowed:
            self.swallowed = True
            response = await self._inner.handle_async_request(request)
            await response.aread()  # the server has applied it by now
            raise httpx.TimeoutException(
                "response lost after the server applied it", request=request
            )
        return await self._inner.handle_async_request(request)


class _SwallowPatchTransport(httpx.AsyncBaseTransport):
    """Loses the PATCH itself: the server never sees it, the client cannot tell."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.swallowed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH" and not self.swallowed:
            self.swallowed = True
            raise httpx.TimeoutException("request lost before the server saw it", request=request)
        return await self._inner.handle_async_request(request)


async def test_uncertain_patch_that_landed_is_reconciled_by_get_and_compare(
    session: SessionState, mock_app: Any
) -> None:
    """The PATCH reached the server; the response did not come back.

    The handler GETs the booking and compares the target state before deciding.
    A notes-only change on purpose: comparing just date/time/party read this as
    "never applied" before CP3 review finding 4, and the caller was told a
    change that had in fact landed had failed. Nothing exercised this path end
    to end until CP5's checklist went looking (see cp5-reliability-checklist).
    """
    transport = _LostPatchResponseTransport(httpx.ASGITransport(app=mock_app.app))
    client = ReservationApiClient(base_url="http://test", transport=transport)
    await client.admin_reset()
    try:
        await handle_find_reservation(session, client, {"confirmation_code": EXISTING_CODE})
        changes = {"notes": "Anniversary, quiet table please"}
        proposal = await handle_modify_reservation(session, client, changes)
        assert proposal.status is ToolStatus.NEEDS_CONFIRMATION

        session.register_user_utterance("yes, that's right")
        applied = await handle_modify_reservation(session, client, changes)

        assert transport.swallowed
        assert applied.status is ToolStatus.OK, applied.message
        assert applied.payload["reconciled"] is True
        assert applied.payload["reservation"]["notes"] == changes["notes"]
        persisted = await client.search(confirmation_code=EXISTING_CODE)
        assert persisted.results[0].notes == changes["notes"]
    finally:
        await client.admin_reset()
        await client.aclose()


async def test_uncertain_patch_that_never_landed_is_reported_as_not_applied(
    session: SessionState, mock_app: Any
) -> None:
    """Same uncertainty, opposite truth: the change did not go through.

    The reconciliation must say so plainly and leave the retry decision with the
    caller — claiming success here is the failure mode the whole path exists to
    prevent.
    """
    transport = _SwallowPatchTransport(httpx.ASGITransport(app=mock_app.app))
    client = ReservationApiClient(base_url="http://test", transport=transport)
    await client.admin_reset()
    try:
        await handle_find_reservation(session, client, {"confirmation_code": EXISTING_CODE})
        changes = {"time": "19:30", "party_size": 4}
        proposal = await handle_modify_reservation(session, client, changes)
        assert proposal.status is ToolStatus.NEEDS_CONFIRMATION

        session.register_user_utterance("yes")
        result = await handle_modify_reservation(session, client, changes)

        assert result.status is ToolStatus.API_ERROR
        assert "did not go through" in result.message
        assert result.payload["retry_advice"] == "ask the caller before retrying"
        persisted = await client.search(confirmation_code=EXISTING_CODE)
        assert (persisted.results[0].time, persisted.results[0].party_size) == ("18:00", 2)
    finally:
        await client.admin_reset()
        await client.aclose()


async def test_modify_without_a_selected_reservation_is_invalid(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_modify_reservation(session, api_client, {"time": "19:30"})
    assert result.status is ToolStatus.INVALID
    assert result.payload["needs_tool"] == "find_reservation"


# --- T5: find -> cancel -> confirm ---------------------------------------------


async def test_t5_find_then_cancel_after_confirmation(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    found = await handle_find_reservation(session, api_client, {"phone": "(310) 555-0147"})
    assert found.status is ToolStatus.OK

    proposal = await handle_cancel_reservation(session, api_client, {})
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION
    assert proposal.payload["readback"]["confirmation_code"] == EXISTING_CODE
    still_live = await api_client.search(confirmation_code=EXISTING_CODE)
    assert still_live.results[0].status == "confirmed"

    session.register_user_utterance("yes, cancel it")
    cancelled = await handle_cancel_reservation(session, api_client, {})

    assert cancelled.status is ToolStatus.OK
    assert cancelled.payload["reservation"]["status"] == "cancelled"
    persisted = await api_client.search(confirmation_code=EXISTING_CODE)
    assert persisted.results[0].status == "cancelled"


@pytest.mark.parametrize("approval", ["cancel it", "cancel that", "go ahead and cancel it"])
async def test_a_cancel_is_approved_by_the_words_that_name_it(
    session: SessionState, api_client: ReservationApiClient, approval: str
) -> None:
    """The 2026-08-02 trap, end to end.

    Asked "shall I cancel it?", callers answer with the cancel verb. Those are
    the same words that refuse a *booking*, and reading them that way made the
    agent ask a caller who had already said yes to say it again.
    """
    await handle_find_reservation(session, api_client, {"phone": "(310) 555-0147"})
    assert (
        await handle_cancel_reservation(session, api_client, {})
    ).status is ToolStatus.NEEDS_CONFIRMATION

    session.register_user_utterance(approval)
    cancelled = await handle_cancel_reservation(session, api_client, {})

    assert cancelled.status is ToolStatus.OK
    persisted = await api_client.search(confirmation_code=EXISTING_CODE)
    assert persisted.results[0].status == "cancelled"


@pytest.mark.parametrize("refusal", ["no", "no, don't cancel it", "never mind", "forget it"])
async def test_a_cancel_is_still_refused_by_a_plain_no(
    session: SessionState, api_client: ReservationApiClient, refusal: str
) -> None:
    """The other direction of the same change: the booking survives a refusal."""
    await handle_find_reservation(session, api_client, {"phone": "(310) 555-0147"})
    await handle_cancel_reservation(session, api_client, {})

    session.register_user_utterance(refusal)
    declined = await handle_cancel_reservation(session, api_client, {})

    assert declined.payload["executed"] is False
    assert declined.payload["declined"] is True
    still_live = await api_client.search(confirmation_code=EXISTING_CODE)
    assert still_live.results[0].status == "confirmed"


async def test_cancel_that_still_abandons_a_pending_booking(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    """The carve-out is scoped to a pending cancel and must not leak into create.

    While a *booking* is on the table, "cancel that" means abandon it — the
    opposite reading of the same two words, decided by which operation is
    pending.
    """
    args = _create_args()
    assert (
        await handle_create_reservation(session, api_client, args)
    ).status is ToolStatus.NEEDS_CONFIRMATION

    session.register_user_utterance("cancel that")
    declined = await handle_create_reservation(session, api_client, args)

    assert declined.payload["executed"] is False
    assert declined.payload["declined"] is True
    assert await _count_reservations(api_client, CALLER_PHONE) == 0


# --- find + mutate proposed in ONE model turn ------------------------------------
#
# CP5 review item 9. The prompt tells the model that when the caller supplied the
# confirmation code and already said what they want done, it may call
# find_reservation and the mutation in the SAME turn — the readback is the
# question. That shortcut is only safe if the confirmation gate is anchored to
# the *caller's* words rather than to the number of tool calls that have gone by,
# so these tests dispatch both calls with no utterance registered between them
# and then check what it takes to make the mutation actually execute.


async def test_find_and_modify_in_one_turn_still_waits_for_a_later_approval(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    session.register_user_utterance(
        "my code is LUMA-4821, please move it to seven thirty for four people"
    )

    # One model response: both calls, no caller line in between.
    found = await handle_find_reservation(session, api_client, {"confirmation_code": EXISTING_CODE})
    changes = {"time": "19:30", "party_size": 4}
    proposal = await handle_modify_reservation(session, api_client, changes)

    assert found.status is ToolStatus.OK
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION
    assert proposal.payload["readback"]["previously"]["time"] == "18:00"
    untouched = await api_client.search(confirmation_code=EXISTING_CODE)
    assert untouched.results[0].time == "18:00", "the same-turn shortcut must not patch anything"

    # The caller's own line, one turn later, is what releases it.
    session.register_user_utterance("yes that's right")
    applied = await handle_modify_reservation(session, api_client, changes)

    assert applied.status is ToolStatus.OK
    assert applied.payload["reservation"]["time"] == "19:30"
    persisted = await api_client.search(confirmation_code=EXISTING_CODE)
    assert (persisted.results[0].time, persisted.results[0].party_size) == ("19:30", 4)


async def test_a_rejection_after_the_one_turn_proposal_leaves_the_booking_alone(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    session.register_user_utterance("code LUMA-4821, cancel it please")

    await handle_find_reservation(session, api_client, {"confirmation_code": EXISTING_CODE})
    proposal = await handle_cancel_reservation(session, api_client, {})
    assert proposal.status is ToolStatus.NEEDS_CONFIRMATION

    session.register_user_utterance("no, don't cancel it")
    declined = await handle_cancel_reservation(session, api_client, {})

    # OK is the *conversational* status — the payload is where "nothing
    # happened" lives, and the API is where it is proven.
    assert declined.payload["executed"] is False
    assert declined.payload["declined"] is True
    assert "did NOT happen" in declined.message
    still_live = await api_client.search(confirmation_code=EXISTING_CODE)
    assert still_live.results[0].status == "confirmed"

    # And the spent proposal must not be revivable by a later bare "yes".
    session.register_user_utterance("yes")
    after = await handle_cancel_reservation(session, api_client, {})
    assert after.status is ToolStatus.NEEDS_CONFIRMATION, (
        "a declined cancellation must be proposed afresh, not resurrected"
    )
    assert (await api_client.search(confirmation_code=EXISTING_CODE)).results[0].status == (
        "confirmed"
    )


async def test_a_correction_after_the_one_turn_proposal_executes_the_corrected_change(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    session.register_user_utterance("LUMA-4821 — move me to seven thirty")

    await handle_find_reservation(session, api_client, {"confirmation_code": EXISTING_CODE})
    first = await handle_modify_reservation(session, api_client, {"time": "19:30"})
    assert first.status is ToolStatus.NEEDS_CONFIRMATION

    session.register_user_utterance("actually, make it eight o'clock")
    corrected = await handle_modify_reservation(session, api_client, {"time": "19:30"})

    assert corrected.status is ToolStatus.CORRECTION_APPLIED
    assert corrected.payload["executed"] is False
    assert (await api_client.search(confirmation_code=EXISTING_CODE)).results[0].time == "18:00"

    # The corrected value gets its own readback, and only then executes.
    reproposed = await handle_modify_reservation(session, api_client, {"time": "20:00"})
    assert reproposed.status is ToolStatus.NEEDS_CONFIRMATION
    assert reproposed.payload["readback"]["time"] == "20:00"
    assert reproposed.payload["readback"]["previously"]["time"] == "18:00"

    session.register_user_utterance("yes")
    applied = await handle_modify_reservation(session, api_client, {"time": "20:00"})

    assert applied.status is ToolStatus.OK
    assert applied.payload["reservation"]["time"] == "20:00"
    persisted = await api_client.search(confirmation_code=EXISTING_CODE)
    assert persisted.results[0].time == "20:00", "the corrected time is the one that lands"


# --- T6: transient failures ------------------------------------------------------


async def test_t6_scripted_503_is_absorbed_by_the_client_retry(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    # The mock API fails the first /availability call for 2026-08-16; the
    # client's single retry must make that invisible to the tool layer.
    result = await handle_check_availability(
        session, api_client, {"date": SUNDAY, "time": "18:00", "party_size": 2}
    )
    assert result.status is ToolStatus.OK
    assert result.payload["available"] is True


async def test_t6_double_503_becomes_api_error_and_feeds_the_handoff(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    transport = _Always503Transport()
    failing = ReservationApiClient(base_url="http://test", transport=transport)
    try:
        failed = await handle_check_availability(
            session, failing, {"date": SUNDAY, "time": "18:00", "party_size": 2}
        )
    finally:
        await failing.aclose()

    assert failed.status is ToolStatus.API_ERROR
    assert transport.request_count == 2, "one call plus the client's single retry"
    assert failed.payload["retry_advice"]
    assert session.api_errors

    handoff = await handle_request_handoff(
        session, api_client, {"reason": "booking system errors while checking availability"}
    )

    assert handoff.status is ToolStatus.HANDOFF
    assert handoff.payload["transfer_queued"] is True
    summary = handoff.payload["summary"]
    assert "System errors" in summary
    assert "availability" in summary
    assert "Next:" in summary


async def test_handoff_failure_is_reported_truthfully(session: SessionState) -> None:
    transport = _Always503Transport()
    failing = ReservationApiClient(base_url="http://test", transport=transport)
    try:
        result = await handle_request_handoff(session, failing, {"reason": "party of 12"})
    finally:
        await failing.aclose()

    assert result.status is ToolStatus.API_ERROR
    assert result.payload["transfer_queued"] is False
    assert "not" in result.message.lower()
    assert session.api_errors, "context is preserved for a retry or a callback"


# --- T7: duplicate + uncertain writes --------------------------------------------


async def test_t7_duplicate_tool_call_after_approval_returns_already_done(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    args = _create_args()
    await handle_create_reservation(session, api_client, args)
    session.register_user_utterance("yes")

    first = await handle_create_reservation(session, api_client, args)
    second = await handle_create_reservation(session, api_client, args)

    assert first.status is ToolStatus.OK
    assert second.status is ToolStatus.ALREADY_DONE
    assert (
        second.payload["reservation"]["reservation_id"]
        == first.payload["reservation"]["reservation_id"]
    )
    assert await _count_reservations(api_client, CALLER_PHONE) == 1


async def test_t7_uncertain_create_replays_the_same_key_and_books_once(
    session: SessionState, api_client: ReservationApiClient, mock_app: Any
) -> None:
    transport = _LostResponseTransport(httpx.ASGITransport(app=mock_app.app))
    lossy = ReservationApiClient(base_url="http://test", transport=transport)
    args = _create_args(date=SATURDAY, time="20:00")
    try:
        await handle_create_reservation(session, lossy, args)
        session.register_user_utterance("yes")
        booked = await handle_create_reservation(session, lossy, args)
    finally:
        await lossy.aclose()

    assert booked.status is ToolStatus.OK
    assert transport.post_count == 2, "exactly one replay of the lost POST"
    assert await _count_reservations(api_client, CALLER_PHONE) == 1, (
        "the same idempotency key must replay, not create a second booking"
    )


# --- validation, handoff-suggestion and disambiguation ---------------------------


async def test_party_above_the_maximum_suggests_a_handoff(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_create_reservation(session, api_client, _create_args(party_size=9))
    assert result.status is ToolStatus.HANDOFF_SUGGESTED
    assert result.payload["reason"] == "party_too_large"
    assert await _count_reservations(api_client, CALLER_PHONE) == 0


async def test_party_above_the_maximum_on_availability_suggests_a_handoff(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_check_availability(
        session, api_client, {"date": FRIDAY, "time": "19:30", "party_size": 12}
    )
    assert result.status is ToolStatus.HANDOFF_SUGGESTED


async def test_unusable_phone_number_reprompts(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_create_reservation(session, api_client, _create_args(phone="555-12"))
    assert result.status is ToolStatus.INVALID
    assert result.payload["field"] == "phone"


async def test_closed_day_is_rejected_before_any_api_call(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_create_reservation(session, api_client, _create_args(date=MONDAY))
    assert result.status is ToolStatus.INVALID
    assert result.payload["reason"] == "closed_day"
    assert "Monday" in result.payload["detail"]


async def test_outside_hours_offers_the_evening_reading(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_create_reservation(session, api_client, _create_args(time="7:30"))
    assert result.status is ToolStatus.INVALID
    assert result.payload["did_you_mean"] == "19:30"


async def test_missing_fields_are_listed_back(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_create_reservation(
        session, api_client, {"name": "Jordan Lee", "date": FRIDAY}
    )
    assert result.status is ToolStatus.INVALID
    assert set(result.payload["missing_fields"]) == {"phone", "time", "party_size"}


async def test_open_ended_availability_asks_for_a_time(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_check_availability(session, api_client, {"date": FRIDAY, "party_size": 2})
    assert result.status is ToolStatus.NEEDS_MORE_INFO


async def test_list_day_probes_the_real_slot_grid(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result = await handle_check_availability(
        session, api_client, {"date": FRIDAY, "party_size": 6, "list_day": True}
    )
    assert result.status is ToolStatus.OK
    times = [slot["time"] for slot in result.payload["slots"]]
    # Straight from the seeded capacity map: only slots with >= 6 remaining.
    assert times == ["17:30", "19:30", "20:00"]


async def test_ambiguous_phone_search_asks_which_booking(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    await api_client.create_reservation(
        ReservationCreateRequest(
            name="Alex Morgan",
            phone=EXISTING_PHONE,
            date=SATURDAY,
            time="20:00",
            party_size=2,
        ),
        idempotency_key="test-second-booking-same-phone",
    )

    ambiguous = await handle_find_reservation(session, api_client, {"phone": EXISTING_PHONE})

    assert ambiguous.status is ToolStatus.NEEDS_DISAMBIGUATION
    assert ambiguous.payload["found"] == 2
    candidates = ambiguous.payload["candidates"]
    assert [candidate["selection_index"] for candidate in candidates] == [1, 2]
    assert all(candidate["phone_masked"] == "+1********47" for candidate in candidates)
    assert session.selected_reservation_id is None, "no booking is selected while ambiguous"

    chosen = await handle_find_reservation(session, api_client, {"selection_index": 2})
    assert chosen.status is ToolStatus.OK
    assert chosen.payload["reservation"]["confirmation_code"] == candidates[1]["confirmation_code"]
    assert session.selected_reservation_id == chosen.payload["reservation"]["reservation_id"]

    out_of_range = await handle_find_reservation(session, api_client, {"selection_index": 9})
    assert out_of_range.status is ToolStatus.INVALID


async def test_selection_index_wins_over_an_echoed_phone_number(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    """Models resend the identifier alongside the choice; that must still select.

    Requiring ``selection_index`` to arrive alone made such a call re-run the
    search, re-offer the same two candidates, and loop the caller through the
    disambiguation question forever.
    """
    await api_client.create_reservation(
        ReservationCreateRequest(
            name="Alex Morgan",
            phone=EXISTING_PHONE,
            date=SATURDAY,
            time="20:00",
            party_size=2,
        ),
        idempotency_key="test-second-booking-for-selection",
    )
    ambiguous = await handle_find_reservation(session, api_client, {"phone": EXISTING_PHONE})
    assert ambiguous.status is ToolStatus.NEEDS_DISAMBIGUATION
    candidates = ambiguous.payload["candidates"]

    chosen = await handle_find_reservation(
        session, api_client, {"phone": EXISTING_PHONE, "selection_index": 2}
    )

    assert chosen.status is ToolStatus.OK, "a selection with the phone attached must not re-search"
    assert chosen.payload["reservation"]["confirmation_code"] == candidates[1]["confirmation_code"]
    assert session.selected_reservation_id == chosen.payload["reservation"]["reservation_id"]


async def test_unknown_phone_finds_nothing_and_does_not_guess(
    session: SessionState, api_client: ReservationApiClient
) -> None:
    result: ToolResult = await handle_find_reservation(
        session, api_client, {"phone": "+13105559999"}
    )
    assert result.status is ToolStatus.OK
    assert result.payload["found"] == 0
    assert session.selected_reservation_id is None
