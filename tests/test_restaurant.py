"""Unit tests for the pure restaurant helpers (no network, no API)."""

from __future__ import annotations

import datetime as dt

import pytest

from voice_agent.restaurant import get_restaurant
from voice_agent.restaurant.profile import (
    DateResolutionError,
    PhoneValidationError,
    mask_confirmation_code,
    mask_phone,
    mask_pii_in_text,
    normalize_phone,
    resolve_date,
    validate_reservation_request,
)

pytestmark = pytest.mark.unit

REFERENCE_TODAY = dt.date(2026, 8, 13)  # a Thursday


# --- normalize_phone ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("3105550199", "+13105550199"),  # bare 10-digit US number
        ("310-555-0199", "+13105550199"),  # punctuation, no country code
        ("(310) 555-0199", "+13105550199"),  # punctuation, parens + space
        ("+1 310-555-0199", "+13105550199"),  # already has +1, with punctuation
        ("+13105550199", "+13105550199"),  # already fully normalized
        ("+442079460958", "+442079460958"),  # international, already +
        ("+44 20 7946 0958", "+442079460958"),  # international, with spaces
    ],
)
def test_normalize_phone(raw: str, expected: str) -> None:
    assert normalize_phone(raw) == expected


def test_normalize_phone_valid_international_kept_as_is() -> None:
    assert normalize_phone("+442071838750") == "+442071838750"


@pytest.mark.parametrize(
    "raw",
    [
        "",  # empty
        "123",  # too few digits (< 7)
        "1234567890123456",  # too many digits (16 > 15)
        "12+34",  # '+' not leading
        "+++1",  # more than one '+'
    ],
)
def test_normalize_phone_rejects_invalid_input(raw: str) -> None:
    with pytest.raises(PhoneValidationError):
        normalize_phone(raw)


# --- mask_phone --------------------------------------------------------------


def test_mask_phone_keeps_prefix_and_last_two_digits() -> None:
    assert mask_phone("+13105550147") == "+1********47"


def test_mask_phone_fully_masks_short_input() -> None:
    assert mask_phone("123") == "***"


# --- mask_confirmation_code ----------------------------------------------------


def test_mask_confirmation_code_keeps_prefix_and_last_char() -> None:
    assert mask_confirmation_code("LUMA-4821") == "LUMA-***1"


# --- mask_pii_in_text ----------------------------------------------------------
#
# For blobs nobody structured: an API error body echoed back into an exception
# message, which lands in a logger.exception traceback (CP5 security sweep).


def test_mask_pii_in_text_masks_a_reservation_body() -> None:
    body = (
        '{"reservation_id":"res_abc","confirmation_code":"LUMA-4821",'
        '"name":"Alex Morgan","phone":"+13105550147","date":"2026-08-14"}'
    )

    masked = mask_pii_in_text(body)

    assert "3105550147" not in masked
    assert "LUMA-4821" not in masked
    assert "LUMA-***1" in masked
    assert "+1********47" in masked


def test_mask_pii_in_text_masks_a_bare_digit_run() -> None:
    assert "3105550147" not in mask_pii_in_text("caller said 3105550147 twice")


def test_mask_pii_in_text_leaves_iso_dates_and_small_numbers_alone() -> None:
    # A masker that eats the date it was meant to preserve is worse than none:
    # no run in an ISO date is longer than four digits.
    text = '{"date":"2026-08-14","time":"19:30","party_size":4,"status":"confirmed"}'

    assert mask_pii_in_text(text) == text


def test_mask_pii_in_text_masks_the_handoff_payload_phone_field() -> None:
    masked = mask_pii_in_text('{"customer_phone":"+13105550147","reason":"party of 12"}')

    assert "3105550147" not in masked
    assert "party of 12" in masked


# Plain-text bodies, not JSON: a transcript line, a prose error message. The
# key-based rule above cannot see either, and both carry a caller identifier
# (CP5 review item 7).


def test_mask_pii_in_text_masks_a_confirmation_code_in_prose() -> None:
    masked = mask_pii_in_text("Booked. Your confirmation code is LUMA-4821, see you Friday.")

    assert "LUMA-4821" not in masked
    assert "LUMA-***1" in masked
    assert "see you Friday" in masked


@pytest.mark.parametrize(
    "formatted",
    ["310-555-0199", "(310) 555-0199", "+1 310-555-0199", "310.555.0199", "555 0199"],
)
def test_mask_pii_in_text_masks_a_formatted_phone_in_prose(formatted: str) -> None:
    masked = mask_pii_in_text(f"I have the phone number {formatted} for this booking.")

    assert formatted not in masked
    assert "555" not in masked, "the middle of the number must not survive"
    assert "this booking" in masked


def test_mask_pii_in_text_leaves_a_dash_joined_error_label_alone() -> None:
    # Only codes whose suffix carries a digit are confirmation codes; an error
    # label is not one, and blanking it would hide the reason for the failure.
    text = "upstream said TEMPORARY-FAILURE while booking"

    assert mask_pii_in_text(text) == text


def test_mask_pii_in_text_leaves_a_spoken_date_and_time_alone() -> None:
    text = "a party of 4 on 2026-08-14 at 19:30, table 12"

    assert mask_pii_in_text(text) == text


def test_mask_pii_in_text_is_idempotent() -> None:
    once = mask_pii_in_text("code LUMA-4821, phone (310) 555-0199, on 2026-08-14")

    assert mask_pii_in_text(once) == once


# --- resolve_date ------------------------------------------------------------


def test_resolve_date_today() -> None:
    assert resolve_date("today", REFERENCE_TODAY) == "2026-08-13"


def test_resolve_date_tomorrow() -> None:
    assert resolve_date("tomorrow", REFERENCE_TODAY) == "2026-08-14"


def test_resolve_date_weekday_name_upcoming() -> None:
    # REFERENCE_TODAY is Thursday 2026-08-13; next Friday is 2026-08-14.
    assert resolve_date("Friday", REFERENCE_TODAY) == "2026-08-14"


def test_resolve_date_weekday_name_matching_today_returns_today() -> None:
    assert resolve_date("Thursday", REFERENCE_TODAY) == "2026-08-13"


def test_resolve_date_weekday_name_is_case_insensitive() -> None:
    assert resolve_date("friday", REFERENCE_TODAY) == "2026-08-14"


def test_resolve_date_iso_passthrough() -> None:
    assert resolve_date("2026-08-20", REFERENCE_TODAY) == "2026-08-20"


def test_resolve_date_this_weekday_prefix() -> None:
    # REFERENCE_TODAY is Thursday 2026-08-13; upcoming Friday is 2026-08-14.
    assert resolve_date("this friday", REFERENCE_TODAY) == "2026-08-14"


def test_resolve_date_next_weekday_prefix() -> None:
    assert resolve_date("next friday", REFERENCE_TODAY) == "2026-08-14"


def test_resolve_date_next_weekday_prefix_is_case_insensitive() -> None:
    # Saturday is 2026-08-15 (weekday 5).
    assert resolve_date("Next Saturday", REFERENCE_TODAY) == "2026-08-15"


def test_resolve_date_invalid_raises() -> None:
    with pytest.raises(DateResolutionError):
        resolve_date("whenever works", REFERENCE_TODAY)


def test_resolve_date_invalid_iso_raises() -> None:
    with pytest.raises(DateResolutionError):
        resolve_date("2026-13-45", REFERENCE_TODAY)


# --- validate_reservation_request --------------------------------------------


def test_validate_reservation_request_ok() -> None:
    profile = get_restaurant()
    result = validate_reservation_request(profile, "2026-08-14", "18:00", 4)
    assert result.ok is True
    assert result.needs_handoff is False


@pytest.mark.parametrize("party_size", [0, -1])
def test_validate_reservation_request_party_too_small(party_size: int) -> None:
    profile = get_restaurant()
    result = validate_reservation_request(profile, "2026-08-14", "18:00", party_size)
    assert result.ok is False
    assert result.needs_handoff is False
    assert result.reason == "party_too_small"


def test_validate_reservation_request_closed_day_monday() -> None:
    profile = get_restaurant()
    # 2026-08-17 is a Monday.
    result = validate_reservation_request(profile, "2026-08-17", "18:00", 2)
    assert result.ok is False
    assert result.needs_handoff is False
    assert result.reason == "closed_day"


def test_validate_reservation_request_outside_hours_too_early() -> None:
    profile = get_restaurant()
    result = validate_reservation_request(profile, "2026-08-14", "16:30", 2)
    assert result.ok is False
    assert result.reason == "outside_hours"


def test_validate_reservation_request_party_too_large_needs_handoff() -> None:
    profile = get_restaurant()
    result = validate_reservation_request(profile, "2026-08-14", "18:00", 9)
    assert result.ok is False
    assert result.needs_handoff is True
    assert result.reason == "party_too_large"


def test_validate_reservation_request_last_seating_2130_is_ok() -> None:
    profile = get_restaurant()
    result = validate_reservation_request(profile, "2026-08-14", "21:30", 2)
    assert result.ok is True


def test_validate_reservation_request_2200_is_outside_hours() -> None:
    profile = get_restaurant()
    # Hours end at 22:00 but that's not a bookable start time (last seating is 21:30).
    result = validate_reservation_request(profile, "2026-08-14", "22:00", 2)
    assert result.ok is False
    assert result.reason == "outside_hours"


def test_validate_reservation_request_off_slot_boundary() -> None:
    profile = get_restaurant()
    result = validate_reservation_request(profile, "2026-08-14", "18:15", 2)
    assert result.ok is False
    assert result.reason == "outside_hours"
