"""The system prompt as a snapshot: what the LLM is told must match what code does.

This project has now been bitten twice by prompt-side and code-side logic
disagreeing about a date (CP1's reference date, CP4 review item 8's duplicated
weekday). Both times the code was right and the prompt was subtly wrong, which
is the failure mode that no amount of tool-layer testing catches — the model
answers confidently from the map it was given.

So the weekday map is checked against
:func:`~voice_agent.restaurant.resolve_date` itself, for every weekday the map
names and from every possible reference weekday, rather than against a
hand-written expectation.
"""

from __future__ import annotations

import datetime as dt

import pytest

from voice_agent.pipeline.prompt import WEEKDAY_MAP_DAYS, build_system_prompt
from voice_agent.restaurant import get_restaurant, resolve_date

pytestmark = pytest.mark.unit

REFERENCE = dt.date(2026, 8, 13)  # a Thursday


def _weekday_lines(prompt: str) -> list[str]:
    return [line for line in prompt.splitlines() if line.startswith("- ") and " = " in line]


def _map_entries(prompt: str) -> list[tuple[str, str]]:
    """``[(weekday_name, iso_date), ...]`` parsed back out of the prompt."""
    entries = []
    for line in _weekday_lines(prompt):
        name, _, rest = line.removeprefix("- ").partition(" = ")
        entries.append((name, rest.split(" ")[0].split("—")[0].strip()))
    return entries


def test_the_weekday_map_is_exactly_one_week_long() -> None:
    entries = _map_entries(build_system_prompt(today=REFERENCE))

    assert len(entries) == WEEKDAY_MAP_DAYS == 7


@pytest.mark.parametrize("offset", range(7))
def test_no_weekday_is_named_twice_from_any_reference_day(offset: int) -> None:
    # An eighth line would repeat one weekday name and make the map ambiguous
    # exactly where it is meant to be authoritative.
    entries = _map_entries(build_system_prompt(today=REFERENCE + dt.timedelta(days=offset)))
    names = [name for name, _ in entries]

    assert len(set(names)) == len(names) == 7


@pytest.mark.parametrize("offset", range(7))
def test_every_mapped_weekday_resolves_the_way_the_code_resolves_it(offset: int) -> None:
    today = REFERENCE + dt.timedelta(days=offset)
    entries = _map_entries(build_system_prompt(today=today))

    for name, iso in entries:
        assert iso == resolve_date(name, today), (
            f"the prompt tells the model {name} is {iso}, but resolve_date disagrees"
        )


def test_the_map_starts_at_today_and_is_contiguous() -> None:
    entries = _map_entries(build_system_prompt(today=REFERENCE))
    dates = [dt.date.fromisoformat(iso) for _, iso in entries]

    assert dates[0] == REFERENCE
    assert dates == [REFERENCE + dt.timedelta(days=n) for n in range(WEEKDAY_MAP_DAYS)]


def test_closed_days_are_marked_in_the_map() -> None:
    profile = get_restaurant()
    prompt = build_system_prompt(profile=profile, today=REFERENCE)

    for line in _weekday_lines(prompt):
        iso = line.removeprefix("- ").partition(" = ")[2].split(" ")[0]
        closed = dt.date.fromisoformat(iso).weekday() in profile.closed_weekdays
        assert ("CLOSED" in line) is closed


def test_the_confirmation_protocol_explains_the_post_barge_in_cycle() -> None:
    # Without this the model narrates a barge-in as a failure ("sorry, that
    # didn't go through") or, worse, as a success — the readback loop is
    # invisible to it otherwise, because from its side the same tool just
    # returned a readback again.
    prompt = build_system_prompt(today=REFERENCE)
    protocol = prompt.partition("CONFIRMATION PROTOCOL")[2].partition("BOOKING FLOW")[0]

    assert "talks over you" in protocol
    assert "cancelled" in protocol
    assert "more than once" in protocol


def test_the_prompt_never_promises_the_model_a_confirmed_argument() -> None:
    prompt = build_system_prompt(today=REFERENCE)

    assert "cannot confirm on the caller's behalf" in prompt


def test_find_then_mutate_is_told_to_happen_in_one_turn() -> None:
    # CP5 live T5: told to "confirm you have the right booking, then proceed",
    # the model spent the caller's last line asking "would you like to cancel
    # that?" without calling the tool, so the readback arrived with no turn
    # left to approve it and the cancellation never executed. The readback the
    # mutation tool returns *is* the confirmation question; a separate turn
    # asking the caller to repeat what they already said is what this forbids.
    flow = build_system_prompt(today=REFERENCE).partition("BOOKING FLOW")[2]

    assert "SAME turn" in flow
    assert "readback" in flow


def test_the_one_turn_find_then_mutate_rule_is_scoped_to_a_supplied_code() -> None:
    # CP5 review item 8: the unqualified rule tells the model to mutate whatever
    # a phone-number search happened to return. The shortcut is only safe when
    # the caller named the booking themselves.
    flow = build_system_prompt(today=REFERENCE).partition("BOOKING FLOW")[2]
    one_turn_rule = flow.partition("SAME turn")[0]

    assert "already supplied the confirmation code" in one_turn_rule
    assert "Without a confirmation code" in flow


def test_phone_numbers_are_read_back_digit_by_digit() -> None:
    # A phone number handed to TTS as "310-555-0199" is spoken with the dashes
    # (or as quantities); the caller cannot check a number they cannot hear.
    speaking = build_system_prompt(today=REFERENCE).partition("HOW TO SPEAK")[2]

    assert "ONE DIGIT AT A TIME" in speaking
    assert "three one zero" in speaking
