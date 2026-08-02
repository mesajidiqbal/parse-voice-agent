"""Did the caller actually hear the readback? — the spoken-form coverage test.

The confirmation machine may only treat an overlapping "yes" as an answer when
the details it is answering *reached the caller*. Before this module that was
decided by "some spoken segment of the readback turn played out", which two
independent reviewers broke the same way: a turn that opens with "Great." or
"Sure, let me check that" arms the confirmation before a single detail has been
said, and a caller who cuts in there books a table they never heard described.

So delivery is decided from content, not from position or count. The problem
that made the first version avoid content is real and stated in
``pipeline/session_wiring.py``: the agent is told to say "seven thirty" for
``19:30`` and "Friday the fourteenth" for ``2026-08-14``, so the words it speaks
deliberately do **not** contain the values being confirmed. The answer is to
generate the *spoken forms* of those values and look for those instead — which
is what this module does, and nothing else.

Three properties are the design:

* **It is a floor, not a transcript check.** Matching is per field and
  order-free, over the accumulated text of the readback turn so far. A caller
  who hears "That's a table for two under Jordan Lee," then "Friday the
  fourteenth at seven thirty." has heard the readback by the second sentence,
  which is exactly when they may answer over the tail.
* **It is generous inside each field and absolute about which fields.** Any one
  of a date's spoken forms counts (weekday, month, day number, "tomorrow"), but
  **every decision-critical field of the operation must be there** — see
  :func:`delivery_requirement`. Being generous per field is what keeps the
  2026-08-02 livelock closed; requiring all of the critical ones is what stops a
  caller approving a slot nobody read to them.
* **A miss costs a turn, never a booking.** Failing to recognise a phrasing
  leaves ``readback_delivered`` false, so a barge-in invalidates and the tool
  re-proposes — bounded by the anti-livelock valve in
  :class:`~voice_agent.conversation.state.SessionState`. Falsely recognising one
  would let an unheard readback be approved, so every judgement call here is
  made in the first direction.

Why "all critical", and not "all but one" (2026-08-02, both reviewers)
---------------------------------------------------------------------

This module first shipped an *all-but-one-field, minimum two* rule, and a live
call broke it: the agent was still working through the name and the phone number
when the caller cut in with "yes", and the booking executed because
everything-but-one was already satisfied. Two reviewers rejected the rule
independently, in the same words — **the omitted field may be exactly what the
caller would have rejected** — and both rejected "all but one of the critical
three" as the identical hole one size down. So the tolerance is not a count any
more; it is a *list*, and which list depends on what the operation would do:

* **CREATE** — ``date``, ``time`` and ``party_size``. ``name``, ``phone`` and
  ``notes`` stay tolerated-if-missing: a caller who mishears their own name
  corrects it, a caller who mishears the time keeps a table they cannot use.
* **MODIFY** — the fields the operation actually *changes*, taken from the
  readback's ``previously`` block. Criticality follows the mutation rather than a
  fixed list: moving a booking to eight o'clock is decided by the eight o'clock.
  A modify that only touches the notes has no critical field of its own, so it
  falls back to the identifying content below and delivery still means something.
* **CANCEL** — the identifying content: the confirmation code, or the date and
  the time together. What the caller has to have heard is *which* booking is
  about to disappear.

The livelock this re-opens is bounded and was accepted by both reviewers:
approval becomes valid the instant the critical content has played, so an
impatient caller produces a retry, not a loop, and the 2-strike valve in
:class:`~voice_agent.conversation.state.SessionState` turns the third go at the
same details into one short closed question.

``phone`` and ``notes`` are deliberately not checkable: the readback turn is not
where the phone number is read back (the prompt puts that with collection, digit
by digit), and a booking usually has no note at all.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from typing import Any

from voice_agent.conversation.confirmation import PendingKind
from voice_agent.core.config import settings

#: The readback fields whose spoken form can be looked for, in the order the
#: agent is told to say them: decision-critical first, so a tail cut-in is
#: already past the bar (see the readback rule in ``pipeline/prompt.py``).
DETAIL_FIELDS: tuple[str, ...] = ("date", "time", "party_size", "name", "confirmation_code")

#: What a create cannot be approved without. These three *are* the reservation;
#: the rest of the readback identifies who it is for.
CREATE_CRITICAL_FIELDS: frozenset[str] = frozenset({"date", "time", "party_size"})

#: The alternative ways a readback can say *which* booking it is about. Any one
#: of them is enough on its own — the agent reads the code out character by
#: character when it has it, and names the day and the time when it does not.
IDENTIFYING_FIELD_SETS: tuple[frozenset[str], ...] = (
    frozenset({"confirmation_code"}),
    frozenset({"date", "time"}),
)

_ONES: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS: dict[int, str] = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}

#: Ordinals that are not the cardinal plus "th".
_IRREGULAR_ORDINALS: dict[str, str] = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}

#: Keeps ``:`` so "7:30" survives normalization, and ``'`` so "o'clock" does.
_NON_TOKEN_RE = re.compile(r"[^a-z0-9:']+")


def normalize_spoken(text: str) -> str:
    """Lowercase, drop punctuation (keeping ``:`` and ``'``), collapse whitespace."""
    return " ".join(_NON_TOKEN_RE.sub(" ", text.casefold()).split())


def cardinal(value: int) -> str:
    """``14 -> "fourteen"``, ``21 -> "twenty one"``. Defined for 0..59."""
    if value < len(_ONES):
        return _ONES[value]
    tens, ones = divmod(value, 10)
    base = _TENS[tens]
    return base if ones == 0 else f"{base} {_ONES[ones]}"


def ordinal(value: int) -> str:
    """``14 -> "fourteenth"``, ``21 -> "twenty first"``, ``30 -> "thirtieth"``."""
    head, _, tail = cardinal(value).rpartition(" ")
    word = _IRREGULAR_ORDINALS.get(tail)
    if word is None:
        word = f"{tail[:-1]}ieth" if tail.endswith("y") else f"{tail}th"
    return f"{head} {word}".strip()


def _contains(normalized: str, phrase: str) -> bool:
    """Word-boundary containment, so "two" does not match inside "twofold"."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalized) is not None


def _contains_any(normalized: str, phrases: Iterable[str]) -> bool:
    return any(_contains(normalized, phrase) for phrase in phrases)


def _name_forms(value: Any) -> tuple[str, ...]:
    """The parts of a name worth listening for.

    Names are spoken verbatim, so this only has to survive the agent using the
    first name alone. Tokens shorter than three characters are dropped when
    longer ones exist — "Al" would match too much on its own.
    """
    tokens = [token for token in normalize_spoken(str(value)).split() if token]
    if not tokens:
        return ()
    long_tokens = [token for token in tokens if len(token) >= 3]
    return tuple(long_tokens or tokens)


def _date_forms(value: Any) -> tuple[str, ...]:
    """Weekday, month, day-of-month and the relative words for an ISO date.

    Any one of them identifies the day inside the week-wide window the agent is
    allowed to book in, which is why this field is satisfied by a single hit.
    """
    try:
        day = dt.date.fromisoformat(str(value))
    except ValueError:
        return ()
    forms = [
        day.isoformat(),
        day.strftime("%A").casefold(),
        day.strftime("%B").casefold(),
        str(day.day),
        cardinal(day.day),
        ordinal(day.day),
    ]
    # Relative words only for the days they actually mean, resolved against the
    # same reference date `restaurant.resolve_date` uses.
    offset = (day - settings.reference_today).days
    if offset == 0:
        forms += ["today", "tonight", "this evening"]
    elif offset == 1:
        forms += ["tomorrow", "tomorrow evening"]
    return tuple(forms)


#: What has to accompany a bare hour word before it counts as a time. Without one
#: of these, "a table for two" would satisfy both the party size and a 14:00
#: booking off the same word — the cheapest possible way to look like the details
#: were read out.
_HOUR_MARKERS: tuple[str, ...] = ("o'clock", "oclock", "pm", "am", "sharp")


def _time_is_spoken(normalized: str, value: Any) -> bool:
    """Whether ``HH:MM`` was said, in digits or in words.

    A bare hour word is never enough on its own: the hour needs its minutes
    ("seven thirty", "half past seven"), a marker (:data:`_HOUR_MARKERS`), or the
    digits. "Noon" and "midnight" stand for themselves.
    """
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", str(value).strip())
    if match is None:
        return False
    hour24, minute = int(match.group(1)), int(match.group(2))
    hour12 = hour24 % 12 or 12
    if _contains_any(normalized, (f"{hour24:02d}:{minute:02d}", f"{hour12}:{minute:02d}")):
        return True
    if hour24 == 12 and minute == 0 and _contains(normalized, "noon"):
        return True
    if hour24 == 0 and minute == 0 and _contains(normalized, "midnight"):
        return True
    if not _contains(normalized, cardinal(hour12)):
        return False
    if minute == 0:
        return _contains_any(normalized, _HOUR_MARKERS)
    minute_forms = [cardinal(minute), f"{minute:02d}", str(minute)]
    if minute == 30:
        minute_forms.append("half")
    if minute == 15:
        minute_forms.append("quarter")
    return _contains_any(normalized, minute_forms)


def _party_forms(value: Any) -> tuple[str, ...]:
    try:
        size = int(value)
    except (TypeError, ValueError):
        return ()
    return (str(size), cardinal(size))


#: How a spoken digit comes back from STT when a code is read out character by
#: character. "oh" is how people say a zero in a string of characters.
_SPOKEN_DIGITS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_SPOKEN_DIGIT_RE = re.compile(r"(?<!\w)(" + "|".join(_SPOKEN_DIGITS) + r")(?!\w)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

#: Shortest condensed code worth looking for. A code is ``LUMA-`` plus four hex
#: characters, so eight; anything under this is too short for containment on a
#: separator-free string to mean anything, and matching it would be a false
#: positive in the one direction this module must not fail in.
MIN_CODE_CHARS = 6


def _condense_code(text: str) -> str:
    """Spelled digits as digits, everything that is not alphanumeric removed.

    The prompt has the agent say "L - U - M - A - four - eight - two - one", so
    the separators are the whole problem: the only stable comparison is between
    ``LUMA-4821`` and that sentence with both stripped down to ``luma4821``.
    """
    digits = _SPOKEN_DIGIT_RE.sub(lambda match: _SPOKEN_DIGITS[match.group(1)], text)
    return _NON_ALNUM_RE.sub("", digits)


def _code_is_spoken(normalized: str, value: Any) -> bool:
    """Whether a confirmation code was read out, however it was punctuated."""
    target = _condense_code(normalize_spoken(str(value)))
    if len(target) < MIN_CODE_CHARS:
        return False
    return target in _condense_code(normalized)


def checkable_fields(readback: Mapping[str, Any]) -> tuple[str, ...]:
    """Which of :data:`DETAIL_FIELDS` this readback actually carries."""
    return tuple(
        field
        for field in DETAIL_FIELDS
        if readback.get(field) is not None and str(readback.get(field)).strip()
    )


def changed_fields(readback: Mapping[str, Any]) -> frozenset[str]:
    """Which checkable fields a modify readback would actually move.

    Read from the readback's own ``previously`` block, which the modify tool
    fills with the booking as it stands today. Empty for anything without one —
    a create, a cancel, or a modify that only touches the notes — which is what
    sends :func:`delivery_requirement` to the identifying content instead.
    """
    previously = readback.get("previously")
    if not isinstance(previously, Mapping):
        return frozenset()
    return frozenset(
        field
        for field in DETAIL_FIELDS
        if field in previously and readback.get(field) != previously.get(field)
    )


def delivery_requirement(
    readback: Mapping[str, Any], kind: PendingKind
) -> tuple[frozenset[str], ...]:
    """The decision-critical content of ``readback``, as alternatives.

    Any *one* of the returned sets, spoken in full, is delivery. An empty result
    means this module cannot vouch for the readback at all, and the whole point
    of it is to refuse rather than guess — see :func:`readback_reached_caller`.
    No returned set is ever empty, because an empty one would be satisfied by
    silence.
    """
    present = frozenset(checkable_fields(readback))
    if kind is PendingKind.CREATE:
        # All three or nothing: a create readback missing one of them is not a
        # create readback this module knows how to check.
        return (CREATE_CRITICAL_FIELDS,) if present >= CREATE_CRITICAL_FIELDS else ()
    if kind is PendingKind.MODIFY:
        changed = changed_fields(readback) & present
        if changed:
            return (changed,)
    return tuple(option for option in IDENTIFYING_FIELD_SETS if option <= present)


def evidenced_fields(readback: Mapping[str, Any], spoken: str) -> frozenset[str]:
    """Which readback fields ``spoken`` shows the caller was told about."""
    normalized = normalize_spoken(spoken)
    if not normalized:
        return frozenset()
    found: set[str] = set()
    for field in checkable_fields(readback):
        value = readback[field]
        if field == "time":
            matched = _time_is_spoken(normalized, value)
        elif field == "confirmation_code":
            matched = _code_is_spoken(normalized, value)
        else:
            forms = {
                "name": _name_forms,
                "date": _date_forms,
                "party_size": _party_forms,
            }[field](value)
            matched = _contains_any(normalized, forms)
        if matched:
            found.add(field)
    return frozenset(found)


def readback_reached_caller(readback: Mapping[str, Any], spoken: str, kind: PendingKind) -> bool:
    """Whether ``spoken`` carries the decision-critical content of ``readback``.

    ``kind`` is what the operation would *do*, and it is an argument rather than
    an inference from the readback's shape because getting it wrong the quiet way
    — reading a modify as a cancel because its ``previously`` block was missing —
    would silently lower the bar. Callers hold the pending operation and know.

    ``False`` for a readback this module cannot vouch for (no checkable field, a
    create missing one of its critical three): the whole point of the module is
    to stop saying "delivered" about speech nobody has checked.
    """
    options = delivery_requirement(readback, kind)
    if not options:
        return False
    evidenced = evidenced_fields(readback, spoken)
    return any(option <= evidenced for option in options)


__all__ = [
    "CREATE_CRITICAL_FIELDS",
    "DETAIL_FIELDS",
    "IDENTIFYING_FIELD_SETS",
    "MIN_CODE_CHARS",
    "cardinal",
    "changed_fields",
    "checkable_fields",
    "delivery_requirement",
    "evidenced_fields",
    "normalize_spoken",
    "ordinal",
    "readback_reached_caller",
]
