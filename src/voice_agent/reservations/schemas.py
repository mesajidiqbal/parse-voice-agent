"""Pydantic request/response models + typed domain errors for the reservation API.

Field constraints mirror ``app.py`` in the mock API starter exactly (party
size 1-8, name 2-100 chars, phone 7-30 chars) so client-side validation fails
the same requests the server would reject.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# Imported from the module rather than the package so this stays a pure model
# module: `voice_agent.restaurant` loads settings on import, `profile` does not.
from voice_agent.restaurant.profile import mask_pii_in_text


class RestaurantInfo(BaseModel):
    name: str
    timezone: str
    hours: str
    slot_minutes: int
    max_standard_party_size: int


class HealthResponse(BaseModel):
    status: str


class AlternativeSlot(BaseModel):
    date: str
    time: str
    remaining_capacity: int


class AvailabilityResponse(BaseModel):
    available: bool
    date: str
    time: str
    party_size: int
    remaining_capacity: int
    alternatives: list[AlternativeSlot] = Field(default_factory=list)


class ReservationCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=7, max_length=30)
    date: str
    time: str
    party_size: int = Field(ge=1, le=8)
    notes: str | None = None


class ReservationUpdateRequest(BaseModel):
    date: str | None = None
    time: str | None = None
    party_size: int | None = Field(default=None, ge=1, le=8)
    notes: str | None = None


class Reservation(BaseModel):
    reservation_id: str
    confirmation_code: str
    name: str
    phone: str
    date: str
    time: str
    party_size: int
    notes: str | None = None
    status: str
    # The starter's pre-seeded existing reservation (res_existing_4821) has no
    # created_at field; only reservations created via POST get one. Optional
    # to match the mock API's actual behavior, not just its happy-path schema.
    created_at: str | None = None


class SearchResponse(BaseModel):
    results: list[Reservation]


class HandoffRequest(BaseModel):
    reason: str
    customer_phone: str | None = None
    conversation_summary: str


class HandoffResponse(BaseModel):
    handoff_id: str
    status: str
    reason: str
    customer_phone: str | None = None
    conversation_summary: str


class AdminResetResponse(BaseModel):
    status: str


# --- Typed domain errors ----------------------------------------------------
#
# The client maps every HTTP failure mode from the contract to one of these
# so callers never have to inspect status codes or ``detail`` dicts directly.


class ReservationApiError(Exception):
    """Base class for all typed reservation-API errors."""


class SlotInvalidError(ReservationApiError):
    """422 INVALID_SLOT: (date, time) isn't on the API's seeded grid. Graceful, not a crash."""

    def __init__(self, date: str, time: str) -> None:
        self.date = date
        self.time = time
        super().__init__(f"INVALID_SLOT for {date} {time}")


class SlotUnavailableError(ReservationApiError):
    """409 SLOT_UNAVAILABLE, from create or update, carrying API-supplied alternatives."""

    def __init__(self, alternatives: list[AlternativeSlot]) -> None:
        self.alternatives = alternatives
        super().__init__(f"SLOT_UNAVAILABLE, {len(alternatives)} alternative(s) offered")


class NotFoundError(ReservationApiError):
    """404 NOT_FOUND for a reservation_id."""

    def __init__(self, reservation_id: str) -> None:
        self.reservation_id = reservation_id
        super().__init__(f"NOT_FOUND: {reservation_id}")


class AlreadyCancelledError(ReservationApiError):
    """409 ALREADY_CANCELLED on an update to a cancelled reservation."""

    def __init__(self, reservation_id: str) -> None:
        self.reservation_id = reservation_id
        super().__init__(f"ALREADY_CANCELLED: {reservation_id}")


class SearchCriteriaError(ReservationApiError):
    """422 SEARCH_CRITERIA_REQUIRED: neither phone nor confirmation_code was given."""


class TemporaryAPIError(ReservationApiError):
    """503 TEMPORARY_UPSTREAM_FAILURE that survived the client's single built-in retry."""

    def __init__(self, retry_after_ms: int) -> None:
        self.retry_after_ms = retry_after_ms
        super().__init__(f"TEMPORARY_UPSTREAM_FAILURE, retry_after_ms={retry_after_ms}")


class UncertainWriteError(ReservationApiError):
    """A write (create/update) timed out with an unknown server-side outcome.

    No automatic retry happens inside the client for these — the caller
    decides: create must retry with the SAME idempotency key (the API
    guarantees replay); update should GET and compare state before retrying.
    """

    def __init__(self, operation: str, detail: str) -> None:
        self.operation = operation
        super().__init__(f"Uncertain outcome for {operation}: {detail}")


class UnexpectedApiError(ReservationApiError):
    """Any non-2xx response the client has no specific mapping for.

    Carries the status code and a short snippet of the response body (never the
    request payload). The snippet is **masked before it is truncated**: this
    error is raised from inside ``@log_operation``-decorated client methods, so
    its message lands in a ``logger.exception`` traceback, and a body that
    echoes a reservation or a rejected field value would otherwise put a raw
    phone number or confirmation code in the log. Truncation alone never made
    that claim true — the identifiers sit at the front of those bodies.
    """

    _SNIPPET_MAX_LEN = 200

    def __init__(self, status_code: int, body_snippet: str) -> None:
        self.status_code = status_code
        snippet = mask_pii_in_text(body_snippet)[: self._SNIPPET_MAX_LEN]
        self.body_snippet = snippet
        super().__init__(f"Unexpected {status_code} response: {snippet}")
