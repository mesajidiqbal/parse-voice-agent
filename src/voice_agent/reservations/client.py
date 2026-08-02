"""Async HTTP client for the Luma Bistro mock reservation API.

Retry policy (see docs/ARCHITECTURE_DECISIONS.md #7):

- Reads (health, restaurant, availability, search) retry ONCE on a 503 or a
  timeout, honoring the server's ``retry_after_ms`` (503 body) via
  ``asyncio.sleep``. A second failure raises :class:`TemporaryAPIError`.
- ``create_reservation`` never retries inside the client. A timeout raises
  :class:`UncertainWriteError` — the caller must retry with the SAME
  idempotency key (the API guarantees replay), never mint a new one.
- ``update_reservation`` (PATCH) never retries either; a timeout raises
  :class:`UncertainWriteError` — the caller should GET and compare state
  before deciding whether to retry.
- ``cancel_reservation`` retries once on timeout: cancel is idempotent
  server-side, so a blind retry is safe.

One ``httpx.AsyncClient`` per instance. Every HTTP failure mode in the
contract is mapped to a typed domain error from ``schemas.py`` so callers
never inspect status codes directly.
"""

from __future__ import annotations

import asyncio
from types import TracebackType
from typing import Any

import httpx
import structlog

from voice_agent.core.config import settings
from voice_agent.core.logging_setup import log_operation
from voice_agent.reservations.schemas import (
    AdminResetResponse,
    AlreadyCancelledError,
    AlternativeSlot,
    AvailabilityResponse,
    HandoffRequest,
    HandoffResponse,
    HealthResponse,
    NotFoundError,
    Reservation,
    ReservationCreateRequest,
    ReservationUpdateRequest,
    RestaurantInfo,
    SearchCriteriaError,
    SearchResponse,
    SlotInvalidError,
    SlotUnavailableError,
    TemporaryAPIError,
    UncertainWriteError,
    UnexpectedApiError,
)
from voice_agent.restaurant import mask_confirmation_code, mask_phone

logger = structlog.get_logger(__name__)


def _extract_retry_after_ms(response: httpx.Response) -> int:
    try:
        detail = response.json().get("detail", {})
        return int(detail.get("retry_after_ms", 0))
    except Exception:
        return 0


def _alternatives_from_detail(response: httpx.Response) -> list[AlternativeSlot]:
    try:
        detail = response.json().get("detail", {})
    except Exception:
        detail = {}
    return [AlternativeSlot.model_validate(a) for a in detail.get("alternatives", [])]


def _is_invalid_slot(response: httpx.Response) -> bool:
    # 422 can be either the API's INVALID_SLOT (dict detail) or FastAPI body
    # validation (list detail); only the former is a slot-existence outcome.
    try:
        detail = response.json().get("detail")
    except Exception:
        return False
    return isinstance(detail, dict) and detail.get("code") == "INVALID_SLOT"


def _raise_for_unexpected_status(response: httpx.Response) -> None:
    """Raise :class:`UnexpectedApiError` for any non-2xx status left unhandled above.

    Called last, after every specific mapping (404/409/422/503/...) has had a
    chance to raise its own typed error, so this only ever catches genuinely
    unmapped failure modes.
    """
    if response.is_success:
        return
    raise UnexpectedApiError(response.status_code, response.text)


class ReservationApiClient:
    """Typed async client for every endpoint in the mock reservation API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url or settings.reservation_api_base_url,
            timeout=timeout if timeout is not None else settings.api_timeout_secs,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> ReservationApiClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _request_with_read_retry(
        self, method: str, url: str, **kwargs: Any
    ) -> httpx.Response:
        """Idempotent GET-style request: retry exactly once on 503 or timeout."""
        retry_after_ms = 0
        try:
            response = await self._client.request(method, url, **kwargs)
            if response.status_code != 503:
                return response
            retry_after_ms = _extract_retry_after_ms(response)
        except httpx.TimeoutException:
            pass  # one retry, attempted immediately below (no server-given delay to honor)

        if retry_after_ms:
            await asyncio.sleep(retry_after_ms / 1000)
        try:
            response = await self._client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise TemporaryAPIError(retry_after_ms) from exc
        if response.status_code == 503:
            raise TemporaryAPIError(_extract_retry_after_ms(response) or retry_after_ms)
        return response

    @log_operation("RESERVATION_API_HEALTH")
    async def health(self) -> HealthResponse:
        response = await self._request_with_read_retry("GET", "/health")
        _raise_for_unexpected_status(response)
        return HealthResponse.model_validate(response.json())

    @log_operation("RESERVATION_API_RESTAURANT")
    async def get_restaurant(self) -> RestaurantInfo:
        response = await self._request_with_read_retry("GET", "/restaurant")
        _raise_for_unexpected_status(response)
        return RestaurantInfo.model_validate(response.json())

    @log_operation("RESERVATION_API_AVAILABILITY")
    async def check_availability(
        self, date: str, time: str, party_size: int
    ) -> AvailabilityResponse:
        response = await self._request_with_read_retry(
            "GET", "/availability", params={"date": date, "time": time, "party_size": party_size}
        )
        if response.status_code == 422 and _is_invalid_slot(response):
            raise SlotInvalidError(date, time)
        _raise_for_unexpected_status(response)
        return AvailabilityResponse.model_validate(response.json())

    @log_operation("RESERVATION_API_CREATE", redact=("payload",))
    async def create_reservation(
        self, payload: ReservationCreateRequest, idempotency_key: str
    ) -> Reservation:
        try:
            response = await self._client.post(
                "/reservations",
                json=payload.model_dump(exclude_none=True),
                headers={"Idempotency-Key": idempotency_key},
            )
        except httpx.TimeoutException as exc:
            raise UncertainWriteError("create", "timeout on POST /reservations") from exc
        if response.status_code == 409:
            raise SlotUnavailableError(_alternatives_from_detail(response))
        if response.status_code == 422 and _is_invalid_slot(response):
            raise SlotInvalidError(payload.date, payload.time)
        if response.status_code == 503:
            raise TemporaryAPIError(_extract_retry_after_ms(response))
        _raise_for_unexpected_status(response)
        reservation = Reservation.model_validate(response.json())
        logger.info(
            "RESERVATION_CREATED",
            confirmation_code=mask_confirmation_code(reservation.confirmation_code),
            masked_phone=mask_phone(reservation.phone),
        )
        return reservation

    # Both search criteria are caller identifiers: the confirmation code is the
    # credential that authorises modifying or cancelling a booking, so it is
    # redacted from the error-path parameter dump alongside the phone number.
    @log_operation("RESERVATION_API_SEARCH", redact=("phone", "confirmation_code"))
    async def search(
        self, *, phone: str | None = None, confirmation_code: str | None = None
    ) -> SearchResponse:
        if not phone and not confirmation_code:
            raise SearchCriteriaError("Provide phone or confirmation_code")
        params: dict[str, str] = {}
        if phone:
            params["phone"] = phone
        if confirmation_code:
            params["confirmation_code"] = confirmation_code
        response = await self._request_with_read_retry("GET", "/reservations/search", params=params)
        if response.status_code == 422:
            raise SearchCriteriaError("Provide phone or confirmation_code")
        _raise_for_unexpected_status(response)
        return SearchResponse.model_validate(response.json())

    @log_operation("RESERVATION_API_UPDATE", redact=("payload",))
    async def update_reservation(
        self, reservation_id: str, payload: ReservationUpdateRequest
    ) -> Reservation:
        try:
            response = await self._client.patch(
                f"/reservations/{reservation_id}", json=payload.model_dump(exclude_none=True)
            )
        except httpx.TimeoutException as exc:
            raise UncertainWriteError(
                "update", f"timeout on PATCH /reservations/{reservation_id}"
            ) from exc
        if response.status_code == 404:
            raise NotFoundError(reservation_id)
        if response.status_code == 409:
            detail = response.json().get("detail", {})
            if detail.get("code") == "ALREADY_CANCELLED":
                raise AlreadyCancelledError(reservation_id)
            raise SlotUnavailableError(_alternatives_from_detail(response))
        if response.status_code == 422 and _is_invalid_slot(response):
            raise SlotInvalidError(payload.date or "(unchanged)", payload.time or "(unchanged)")
        if response.status_code == 503:
            raise TemporaryAPIError(_extract_retry_after_ms(response))
        _raise_for_unexpected_status(response)
        return Reservation.model_validate(response.json())

    @log_operation("RESERVATION_API_CANCEL")
    async def cancel_reservation(self, reservation_id: str) -> Reservation:
        url = f"/reservations/{reservation_id}/cancel"
        try:
            response = await self._client.post(url)
        except httpx.TimeoutException:
            try:
                response = await self._client.post(url)
            except httpx.TimeoutException as exc:
                raise UncertainWriteError(
                    "cancel", f"timeout on POST {url} (retried once)"
                ) from exc
        if response.status_code == 404:
            raise NotFoundError(reservation_id)
        if response.status_code == 503:
            raise TemporaryAPIError(_extract_retry_after_ms(response))
        _raise_for_unexpected_status(response)
        return Reservation.model_validate(response.json())

    @log_operation("RESERVATION_API_HANDOFF", redact=("payload",))
    async def submit_handoff(self, payload: HandoffRequest) -> HandoffResponse:
        try:
            response = await self._client.post(
                "/handoff", json=payload.model_dump(exclude_none=True)
            )
        except httpx.TimeoutException as exc:
            raise UncertainWriteError("handoff", "timeout on POST /handoff") from exc
        if response.status_code == 503:
            raise TemporaryAPIError(_extract_retry_after_ms(response))
        _raise_for_unexpected_status(response)
        return HandoffResponse.model_validate(response.json())

    @log_operation("RESERVATION_API_ADMIN_RESET")
    async def admin_reset(self) -> AdminResetResponse:
        # Intentional use of the read-retry path: test-only idempotent reset endpoint.
        response = await self._request_with_read_retry("POST", "/admin/reset")
        _raise_for_unexpected_status(response)
        return AdminResetResponse.model_validate(response.json())
