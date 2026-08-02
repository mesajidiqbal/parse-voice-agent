"""Restaurant facts + generic, profile-parameterized pure helpers.

``RestaurantProfile`` holds one restaurant's frozen facts (name, timezone,
closed weekdays, hours, slot length, max standard party size). The helpers
below never hardcode a specific restaurant's constants — ``validate_reservation_request``
takes the profile explicitly, so adding a second restaurant only means adding
a new profile module + a dict entry in ``voice_agent.restaurant`` (see
``restaurant/luma_bistro.py``); nothing here changes.

``normalize_phone``, ``resolve_date`` and ``mask_phone`` are restaurant-agnostic
(no profile dependency) but live here alongside ``validate_reservation_request``
because they're all small, pure, phone/date utilities used together at the
same call sites (tool argument normalization before hitting the reservation API).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


class DateResolutionError(ValueError):
    """Raised when a date phrase or ISO string cannot be resolved."""


class PhoneValidationError(ValueError):
    """Raised when a phone number fails normalization sanity checks (CP3 tools reprompt)."""


@dataclass(frozen=True, slots=True)
class RestaurantProfile:
    """Frozen facts for one restaurant. Add a second restaurant by adding a profile, not code."""

    name: str
    timezone: str
    closed_weekdays: frozenset[int]  # date.weekday() convention: Monday=0 .. Sunday=6
    hours_open: str  # "HH:MM", 24h
    hours_close: str  # "HH:MM", 24h
    slot_minutes: int
    max_party: int


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of :func:`validate_reservation_request`."""

    ok: bool
    needs_handoff: bool
    reason: (
        str | None
    )  # None when ok; else "party_too_small" | "party_too_large" | "closed_day" | "outside_hours" | "invalid_date" | "invalid_time_format"
    detail: str


def normalize_phone(raw: str) -> str:
    """Normalize a phone number to ``"+<digits>"``, mirroring the mock API's normalization.

    Strips everything but digits and a leading ``+``, then sanity-checks the
    result before applying the shape rules below. Raises
    :class:`PhoneValidationError` if the cleaned value is empty, has more
    than one ``+`` or a ``+`` anywhere but the first position, or has fewer
    than 7 or more than 15 digits (loose E.164 bounds).

    Shape rules (unchanged): a bare 10-digit US number gets ``+1``
    prepended; an 11-digit number starting with ``1`` gets a ``+``
    prepended; anything already carrying a leading ``+`` (any country code)
    is kept as-is; otherwise 7-15 digits get a ``+`` prepended.
    """
    cleaned = "".join(c for c in raw if c.isdigit() or c == "+")
    if not cleaned:
        raise PhoneValidationError(f"empty phone number: {raw!r}")
    if cleaned.count("+") > 1 or "+" in cleaned[1:]:
        raise PhoneValidationError(f"malformed '+' in phone number: {raw!r}")
    digit_count = len(cleaned) - (1 if cleaned.startswith("+") else 0)
    if digit_count < 7 or digit_count > 15:
        raise PhoneValidationError(f"phone number has {digit_count} digits (must be 7-15): {raw!r}")
    if cleaned.startswith("+"):
        return cleaned
    if len(cleaned) == 10:
        return f"+1{cleaned}"
    if len(cleaned) == 11 and cleaned.startswith("1"):
        return f"+{cleaned}"
    return f"+{cleaned}"


def mask_phone(phone: str) -> str:
    """Mask a phone number for logs: keep a short prefix + last 2 digits.

    Example: ``"+13105550147"`` -> ``"+1********47"``. Phone numbers must
    never reach a log line unmasked; call this at every logging seam.
    """
    if len(phone) < 6:
        return "*" * len(phone)
    prefix, suffix = phone[:2], phone[-2:]
    return f"{prefix}{'*' * (len(phone) - 4)}{suffix}"


def mask_confirmation_code(code: str) -> str:
    """Mask a confirmation code for logs: keep the prefix, hide the rest but its last char.

    Example: ``"LUMA-4821"`` -> ``"LUMA-***1"``. Confirmation codes must
    never reach a log line unmasked; call this at every logging seam.
    """
    prefix, sep, tail = code.rpartition("-")
    if not sep:
        # No dash-delimited suffix to mask; fall back to masking everything but
        # the last character of the whole code.
        if len(code) < 2:
            return "*" * len(code)
        return f"{'*' * (len(code) - 1)}{code[-1]}"
    if not tail:
        return f"{prefix}{sep}"
    return f"{prefix}{sep}{'*' * (len(tail) - 1)}{tail[-1]}"


#: JSON keys whose *values* are caller identifiers, and the masker each needs.
_PII_JSON_RE = re.compile(
    r'"(phone|customer_phone|confirmation_code)"\s*:\s*"([^"]*)"', re.IGNORECASE
)
#: A run of 7+ consecutive digits is a phone number, not a date or a party size.
#: ISO dates ("2026-08-14") have no run longer than four, so they survive intact
#: — a masker that eats the date it was meant to keep is worse than none.
_DIGIT_RUN_RE = re.compile(r"\d{7,}")
#: A confirmation code sitting in prose rather than under a JSON key ("your code
#: is LUMA-4821"). The suffix must contain a digit, so dash-joined error labels
#: ("UPSTREAM-FAILURE") are left alone, and an already-masked ``LUMA-***1``
#: cannot re-match — masking is idempotent.
_TEXT_CODE_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}-(?=[A-Z0-9]{0,7}\d)[A-Z0-9]{2,8}\b")
#: A phone number a human (or a TTS-facing transcript) formatted: digit groups
#: joined by spaces, hyphens, dots or parens. The pattern is deliberately loose
#: and the decision is made in :func:`_mask_formatted_phone` — a regex tight
#: enough to exclude "2026-08-14" on its own is a regex nobody can review.
_FORMATTED_PHONE_RE = re.compile(r"\+?\d[\d ().-]{5,20}\d")
#: Any ISO date inside a candidate disqualifies it: a date is not a phone number.
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _mask_formatted_phone(match: re.Match[str]) -> str:
    candidate = match.group(0)
    if _ISO_DATE_RE.search(candidate):
        return candidate
    digits = "".join(char for char in candidate if char.isdigit())
    if not 7 <= len(digits) <= 15:  # too short to be a number, or an id, not a phone
        return candidate
    return mask_phone(f"+{digits}" if candidate.startswith("+") else digits)


def mask_pii_in_text(text: str) -> str:
    """Mask phone numbers and confirmation codes inside free-form text.

    For the places where a caller identifier can reach a log line inside a blob
    nobody structured — an API error body echoed back, a serialized payload, a
    transcript line — and so cannot be masked field by field at the call site.

    Four passes, narrowest first: JSON values under a known key, confirmation
    codes in prose, phone numbers a human formatted (``(310) 555-0199``,
    ``310-555-0199``), then any remaining bare run of 7+ digits. Exact
    whitespace in the matched JSON is not preserved; this output is for humans
    reading logs, not for parsing.
    """

    def _mask_json_value(match: re.Match[str]) -> str:
        key, value = match.group(1), match.group(2)
        masker = mask_confirmation_code if key.casefold() == "confirmation_code" else mask_phone
        return f'"{key}": "{masker(value)}"'

    masked = _PII_JSON_RE.sub(_mask_json_value, text)
    masked = _TEXT_CODE_RE.sub(lambda match: mask_confirmation_code(match.group(0)), masked)
    masked = _FORMATTED_PHONE_RE.sub(_mask_formatted_phone, masked)
    return _DIGIT_RUN_RE.sub(lambda match: mask_phone(match.group(0)), masked)


def resolve_date(text_or_iso: str, reference_today: dt.date) -> str:
    """Resolve "today" / "tomorrow" / a weekday name / an ISO date to an ISO date string.

    Weekday names resolve to the next occurrence on or after ``reference_today``
    (including today itself if it already falls on that weekday). Raises
    :class:`DateResolutionError` if nothing matches and the text isn't a valid
    ISO ``YYYY-MM-DD`` date.
    """
    normalized = text_or_iso.strip().lower()
    # "this"/"next" both resolve to the same upcoming on-or-after occurrence;
    # the "next Friday might mean the *following* week" ambiguity is left to
    # readback confirmation rather than guessed at here.
    for prefix in ("this ", "next "):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    if normalized == "today":
        return reference_today.isoformat()
    if normalized == "tomorrow":
        return (reference_today + dt.timedelta(days=1)).isoformat()
    if normalized in _WEEKDAYS:
        delta = (_WEEKDAYS[normalized] - reference_today.weekday()) % 7
        return (reference_today + dt.timedelta(days=delta)).isoformat()
    try:
        parsed = dt.date.fromisoformat(text_or_iso.strip())
    except ValueError as exc:
        raise DateResolutionError(f"Could not resolve a date from {text_or_iso!r}") from exc
    return parsed.isoformat()


def _minutes_since_midnight(hh_mm: str) -> int:
    hour_str, _, minute_str = hh_mm.partition(":")
    return int(hour_str) * 60 + int(minute_str)


def validate_reservation_request(
    profile: RestaurantProfile, date: str, time: str, party_size: int
) -> ValidationResult:
    """Structural validation against ``profile`` — no API call.

    Checked in order: party size lower bound (-> reprompt, no handoff), party
    size vs ``max_party`` (-> handoff), date validity, closed weekday, time
    format, and seating-hours/slot-boundary. Slot *existence* on the API's
    seeded grid is NOT checked here — that's the API's authority (422
    ``INVALID_SLOT`` is a graceful conversational outcome, not something this
    function guards against).
    """
    if party_size < 1:
        return ValidationResult(
            ok=False,
            needs_handoff=False,
            reason="party_too_small",
            detail=f"Party size must be at least 1, got {party_size}.",
        )

    if party_size > profile.max_party:
        return ValidationResult(
            ok=False,
            needs_handoff=True,
            reason="party_too_large",
            detail=f"Party of {party_size} exceeds the standard max of {profile.max_party}.",
        )

    try:
        parsed_date = dt.date.fromisoformat(date)
    except ValueError:
        return ValidationResult(
            ok=False,
            needs_handoff=False,
            reason="invalid_date",
            detail=f"{date!r} is not a valid ISO date.",
        )

    if parsed_date.weekday() in profile.closed_weekdays:
        return ValidationResult(
            ok=False,
            needs_handoff=False,
            reason="closed_day",
            detail=f"{profile.name} is closed on {parsed_date.strftime('%A')}.",
        )

    try:
        hour_str, _, minute_str = time.partition(":")
        hour, minute = int(hour_str), int(minute_str)
        if not (0 <= hour < 24 and 0 <= minute < 60):
            raise ValueError
    except ValueError:
        return ValidationResult(
            ok=False,
            needs_handoff=False,
            reason="invalid_time_format",
            detail=f"{time!r} is not a valid HH:MM time.",
        )

    requested = hour * 60 + minute
    open_minutes = _minutes_since_midnight(profile.hours_open)
    last_seating = _minutes_since_midnight(profile.hours_close) - profile.slot_minutes
    if requested < open_minutes or requested > last_seating:
        last_seating_hh_mm = f"{last_seating // 60:02d}:{last_seating % 60:02d}"
        return ValidationResult(
            ok=False,
            needs_handoff=False,
            reason="outside_hours",
            detail=f"{time} is outside seating hours ({profile.hours_open}-{last_seating_hh_mm} last seating).",
        )
    if (requested - open_minutes) % profile.slot_minutes != 0:
        return ValidationResult(
            ok=False,
            needs_handoff=False,
            reason="outside_hours",
            detail=f"{time} is not on a {profile.slot_minutes}-minute slot boundary.",
        )

    return ValidationResult(ok=True, needs_handoff=False, reason=None, detail="ok")
