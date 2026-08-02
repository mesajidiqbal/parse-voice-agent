"""The spoken-form coverage test: what "the caller heard the readback" means.

This is the content half of the re-review's first MUST-FIX. The pipeline half —
which segment, authored when — is asserted on a real pipeline in
``test_confirmation_livelock``; here the question is only whether a given
sentence carries a given readback, because that judgement is what stands between
"the caller answered over the tail of details they had heard" and "the caller
answered over an unrelated pleasantry".

The two directions cost different things and are asserted separately:

* a **false negative** (a real readback not recognised) costs one extra
  confirmation turn, bounded by the anti-livelock valve;
* a **false positive** (a pleasantry accepted as the readback) books a table the
  caller never heard described.

So the phrasing tests are generous — every way the prompt tells the agent to say
a time or a date — and the refusal tests are the ones with teeth.
"""

from __future__ import annotations

import pytest

from voice_agent.conversation.confirmation import PendingKind
from voice_agent.conversation.readback import (
    CREATE_CRITICAL_FIELDS,
    cardinal,
    changed_fields,
    checkable_fields,
    delivery_requirement,
    evidenced_fields,
    ordinal,
    readback_reached_caller,
)

pytestmark = pytest.mark.unit

#: The create readback the tools build for the demo booking, in the order the
#: tool builds it: decision-critical first.
CREATE_READBACK = {
    "date": "2026-08-14",  # a Friday
    "time": "19:30",
    "party_size": 2,
    "name": "Jordan Lee",
    "phone": "+13105550123",
    "notes": None,
}

#: The cancel readback: no name, and a confirmation code instead.
CANCEL_READBACK = {
    "date": "2026-08-14",
    "time": "19:30",
    "party_size": 2,
    "confirmation_code": "LUMA-4821",
}

#: A modify that moves the booking an hour later and nothing else.
MODIFY_READBACK = {
    "date": "2026-08-14",
    "time": "20:30",
    "party_size": 2,
    "notes": None,
    "confirmation_code": "LUMA-4821",
    "previously": {"date": "2026-08-14", "time": "19:30", "party_size": 2},
}


# --- number words -------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, "zero"), (2, "two"), (14, "fourteen"), (20, "twenty"), (21, "twenty one"), (30, "thirty")],
)
def test_cardinals(value: int, expected: str) -> None:
    assert cardinal(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, "first"),
        (2, "second"),
        (3, "third"),
        (4, "fourth"),
        (12, "twelfth"),
        (14, "fourteenth"),
        (20, "twentieth"),
        (21, "twenty first"),
        (30, "thirtieth"),
    ],
)
def test_ordinals(value: int, expected: str) -> None:
    assert ordinal(value) == expected


# --- what counts as having said a field ---------------------------------------


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        # The prompt's own house style: never the stored value, always the words.
        ("Friday the fourteenth of August at seven thirty for two, under Jordan Lee.", 4),
        ("That's Jordan Lee, two people, Friday at half past seven.", 4),
        ("Two of you on the fourteenth at 7:30.", 3),
        ("A table for two on Friday.", 2),
        ("Just to confirm, that's for Jordan.", 1),
        ("Great.", 0),
        ("Sure, let me check that reservation for you.", 0),
        ("", 0),
    ],
)
def test_field_recognition_counts_what_was_actually_said(spoken: str, expected: int) -> None:
    assert len(evidenced_fields(CREATE_READBACK, spoken)) == expected


def test_a_bare_hour_word_is_not_the_time() -> None:
    """ "A table for two" must not also count as saying 19:30 — 2 is the party size.

    Both fields would otherwise be satisfied by the same word whenever the party
    size happens to match the twelve-hour clock, which is the cheapest possible
    way to fake having read the details out.
    """
    two_oclock = {**CREATE_READBACK, "time": "14:00", "party_size": 2}

    assert evidenced_fields(two_oclock, "A table for two.") == {"party_size"}
    # ...and the real thing still lands, because the minutes are zero.
    assert "time" in evidenced_fields(two_oclock, "Two o'clock, for two.")


def test_noon_and_midnight_are_recognised_as_themselves() -> None:
    assert "time" in evidenced_fields({**CREATE_READBACK, "time": "12:00"}, "at noon")
    assert "time" in evidenced_fields({**CREATE_READBACK, "time": "00:00"}, "at midnight")


def test_relative_day_words_only_count_for_the_days_they_mean() -> None:
    """``REFERENCE_TODAY`` is 2026-08-13 in the test environment."""
    today = {**CREATE_READBACK, "date": "2026-08-13"}
    tomorrow = {**CREATE_READBACK, "date": "2026-08-14"}

    assert "date" in evidenced_fields(today, "tonight")
    assert "date" in evidenced_fields(tomorrow, "tomorrow")
    assert "date" not in evidenced_fields(tomorrow, "tonight")


def test_a_yes_word_inside_the_details_is_not_a_field() -> None:
    # The coverage test is about the readback, not about approval: it must not
    # find fields in words that merely sound cooperative.
    assert evidenced_fields(CREATE_READBACK, "That all sounds right, doesn't it.") == frozenset()


# --- which fields are enough --------------------------------------------------
#
# Not a count any more. "All but one, minimum two" was rejected by both reviewers
# of the 2026-08-02 call for the same reason — the omitted field may be exactly
# the one the caller would have rejected — so what is required is a *list*, and
# which list depends on what the operation would do.


def test_a_create_needs_every_decision_critical_field() -> None:
    assert checkable_fields(CREATE_READBACK) == ("date", "time", "party_size", "name")
    assert delivery_requirement(CREATE_READBACK, PendingKind.CREATE) == (CREATE_CRITICAL_FIELDS,)


@pytest.mark.parametrize(
    ("spoken", "delivered"),
    [
        # The three that matter, with the name and the number never said: those
        # stay tolerated-if-missing, so the trailing-word tolerance survives.
        ("Friday at seven thirty for two.", True),
        ("Two of you on the fourteenth at 7:30.", True),
        # Everything except the time — the live 2026-08-02 turn. Three of the
        # four fields the old rule counted, and not one word about when.
        ("That's Jordan Lee, a table for two on Friday the fourteenth.", False),
        # ...and the same hole for each of the other two.
        ("That's Jordan Lee, a table for two at seven thirty.", False),
        ("That's Jordan Lee, on Friday the fourteenth at seven thirty.", False),
        ("A table for two under Jordan Lee.", False),
        ("Great.", False),
    ],
)
def test_a_create_is_delivered_only_once_date_time_and_party_have_all_been_said(
    spoken: str, delivered: bool
) -> None:
    assert readback_reached_caller(CREATE_READBACK, spoken, PendingKind.CREATE) is delivered


@pytest.mark.parametrize(
    ("spoken", "delivered"),
    [
        # Which booking is about to disappear: the day and the time...
        ("Your table on Friday at seven thirty.", True),
        # ...or the code, however the agent punctuates it.
        ("That's booking L - U - M - A - four - eight - two - one.", True),
        ("That's booking LUMA-4821.", True),
        ("Your booking on Friday.", False),
        ("Your booking for two on Friday.", False),
        # Half a code identifies nothing.
        ("That's booking L - U - M - A - four - eight.", False),
    ],
)
def test_a_cancel_is_identified_by_its_code_or_by_the_day_and_the_time(
    spoken: str, delivered: bool
) -> None:
    assert readback_reached_caller(CANCEL_READBACK, spoken, PendingKind.CANCEL) is delivered


def test_a_modify_requires_the_fields_it_actually_changes() -> None:
    """Criticality follows the mutation, not a fixed list (Codex's refinement)."""
    assert changed_fields(MODIFY_READBACK) == frozenset({"time"})
    assert delivery_requirement(MODIFY_READBACK, PendingKind.MODIFY) == (frozenset({"time"}),)

    assert readback_reached_caller(
        MODIFY_READBACK, "Moving that to half past eight.", PendingKind.MODIFY
    )
    # Re-stating what is *not* moving is not the readback of a move.
    assert not readback_reached_caller(
        MODIFY_READBACK, "Still Friday, still two of you.", PendingKind.MODIFY
    )


def test_a_notes_only_modify_falls_back_to_the_identifying_content() -> None:
    """Nothing checkable changes, so delivery means naming the booking instead."""
    notes_only = {**MODIFY_READBACK, "time": "19:30", "notes": "window table"}

    assert changed_fields(notes_only) == frozenset()
    assert delivery_requirement(notes_only, PendingKind.MODIFY) == (
        frozenset({"confirmation_code"}),
        frozenset({"date", "time"}),
    )
    assert readback_reached_caller(
        notes_only, "Friday at seven thirty, adding a window table.", PendingKind.MODIFY
    )
    assert not readback_reached_caller(notes_only, "Adding a window table.", PendingKind.MODIFY)


def test_the_sentences_arrive_one_at_a_time() -> None:
    """Delivery accumulates: the caller may only answer once enough has been said.

    This is the shape of the real turn — the session appends each played-out
    segment and re-asks — so it is asserted the same way.
    """
    heard = ""
    for segment in ("Great.", "That's for Jordan Lee,", "Friday at seven thirty for two."):
        heard = f"{heard} {segment}".strip()
        if segment != "Friday at seven thirty for two.":
            assert not readback_reached_caller(CREATE_READBACK, heard, PendingKind.CREATE)
    assert readback_reached_caller(CREATE_READBACK, heard, PendingKind.CREATE)


def test_a_readback_with_nothing_checkable_is_never_delivered() -> None:
    """Refusing to vouch for it is the point; the valve handles the consequence."""
    assert not readback_reached_caller({}, "Anything at all.", PendingKind.CREATE)
    assert not readback_reached_caller({}, "Anything at all.", PendingKind.CANCEL)
    # A create readback missing one of its critical three cannot be vouched for
    # at all, however much of what is left was said.
    half_a_create = {"date": "2026-08-14", "time": "19:30"}
    assert delivery_requirement(half_a_create, PendingKind.CREATE) == ()
    assert not readback_reached_caller(half_a_create, "Friday at seven thirty.", PendingKind.CREATE)
    # A partly-spoken code is not the code, and a code too short to be one of
    # ours is never matched at all.
    assert not readback_reached_caller(
        {"confirmation_code": "LUMA-4821"}, "L U M A four eight", PendingKind.CANCEL
    )
    assert not readback_reached_caller({"confirmation_code": "A1"}, "a one", PendingKind.CANCEL)
