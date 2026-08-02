"""Confirmation primitives: the pending-operation record and the yes/correction lexicon.

Split out of :mod:`voice_agent.conversation.state` for clarity (the brief allows
splitting once ``state.py`` grows past ~450 lines). ``state.py`` re-exports
:func:`evaluate_confirmation` and every type below, so
``from voice_agent.conversation.state import evaluate_confirmation`` works as
specified.

The lexicon is a **deliberate, explainable heuristic**, not a classifier. Its one
job is to make "did the caller actually approve this readback?" a decision made
in code from the caller's own words — never something the LLM can assert through
a tool argument. It is biased hard toward *not* approving: anything carrying a
correction signal (a digit, a spelled number, a weekday/month word, a field
keyword like "people"/"pm"/"name is", or a correction marker like
"actually"/"wait"/"instead") is a CORRECTION even when it is wrapped in a
cheerful "yes" — "yes but make it 7" must never book the party of 2.

False CORRECTIONs cost one extra confirmation turn. False APPROVALs create a
reservation the caller did not agree to. The asymmetry is the whole design.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

# A normalized tuple of the exact values a mutation would execute with. Two
# calls with the same fingerprint are the same operation; any difference (a
# changed field, a different slot, a different reservation) is a new operation
# and therefore needs its own confirmation.
OperationFingerprint = tuple[str, ...]


class PendingKind(StrEnum):
    """Which mutation a pending operation would perform."""

    CREATE = "create"
    MODIFY = "modify"
    CANCEL = "cancel"


class ConfirmationStatus(StrEnum):
    """Lifecycle of the session's confirmation state machine.

    ``NONE`` -> ``PROPOSED`` (readback returned to the LLM) -> ``CONFIRMED``
    (consumed atomically under the session lock, at most once). There is
    deliberately no boolean "confirmed" flag anywhere on the draft.
    """

    NONE = "none"
    PROPOSED = "proposed"
    CONFIRMED = "confirmed"


class ConfirmationVerdict(StrEnum):
    """What :func:`evaluate_confirmation` made of the caller's utterance."""

    APPROVED = "approved"
    REJECTION = "rejection"
    CORRECTION = "correction"
    UNCLEAR = "unclear"


class ConfirmationOutcome(StrEnum):
    """What the session decided when a mutation tool asked to proceed.

    Distinct from :class:`ConfirmationVerdict`: the verdict is about the words,
    the outcome is about the state machine (a verdict of APPROVED still yields
    ``PROPOSED`` if the utterance predates the readback or was already spent).
    """

    PROPOSED = "proposed"
    APPROVED = "approved"
    REJECTED = "rejected"
    CORRECTION = "correction"
    UNCLEAR = "unclear"


@dataclass(slots=True)
class PendingOperation:
    """A mutation that has been read back to the caller and awaits their approval.

    ``idempotency_key`` is minted once per *confirmed instance* of a create (a
    random UUID, never derived from the fingerprint) and reused for every retry
    of that instance so an uncertain POST can be replayed safely. Modify and
    cancel carry no key: PATCH is reconciled by GET-and-compare and cancel is
    idempotent server-side.
    """

    kind: PendingKind
    fingerprint: OperationFingerprint
    readback: dict[str, Any] = field(default_factory=dict)
    generation: int = 0
    idempotency_key: str | None = None
    status: ConfirmationStatus = ConfirmationStatus.PROPOSED


# --- Lexicon (module constants; deliberate heuristic, documented above) --------

#: Words that may precede a yes-class response without changing its meaning.
LEADING_FILLERS: frozenset[str] = frozenset(
    {
        "um",
        "uh",
        "er",
        "erm",
        "ah",
        "oh",
        "well",
        "so",
        "like",
        "please",
        "hmm",
        "mhm",
        "and",
        "i",
        "id",
        "would",
        "guess",
        "think",
        "say",
    }
)

#: Approval phrases. Matched only at the start of the filler-stripped utterance,
#: so "I'd rather not, yes I'm sure" cannot sneak through on a trailing "yes".
YES_PHRASES: tuple[str, ...] = (
    "yes",
    "yeah",
    "yep",
    "yup",
    "yah",
    "ya",
    "correct",
    "confirm",
    "confirmed",
    "that's right",
    "thats right",
    "that is right",
    "that's correct",
    "thats correct",
    "go ahead",
    "sure",
    "sounds good",
    "sounds great",
    "sounds perfect",
    "perfect",
    "great",
    "please do",
    "book it",
    "do it",
    "lock it in",
    "affirmative",
    "exactly",
    "okay",
    "ok",
    "alright",
    "all right",
    "right",
    "fine",
)

#: Rejection markers. ``not`` is included on purpose ("that's not right").
NEGATION_PHRASES: tuple[str, ...] = (
    "no",
    "nope",
    "nah",
    "negative",
    "not",
    "dont",
    "don't",
    "wrong",
    "incorrect",
    "never mind",
    "nevermind",
    "cancel that",
    "scratch that",
    "forget it",
    "hold off",
)

#: Phrases that begin with "no" but mean assent. Rewritten to "yes" before the
#: negation scan so "no problem" is not read as a refusal. The rewrite is
#: word-boundary *and* whitespace exact: "No, problem with that time" keeps its
#: "no" and is read as the rejection it is.
AFFIRMATIVE_NO_PHRASES: tuple[str, ...] = ("no problem", "no worries")

#: "No" attached to a *thing*, not to the readback. A caller who says "no notes"
#: after the details are read back is volunteering that they have no special
#: request — they are answering a question about the booking's contents, not
#: declining the booking. Read as a rejection (CP5 T1, live run 2026-08-01) it
#: threw away the standing readback and cost the caller two extra turns.
#:
#: These land on UNCLEAR, never on APPROVED. The distinction matters: UNCLEAR
#: keeps the pending confirmation alive and makes the agent read the details
#: back once more, so the caller still has to say a plain yes before anything is
#: booked. The false-approval guard the rest of this module exists for is
#: untouched; only a false *rejection* is removed. Matching is on the whole
#: utterance, so "no notes, and cancel the whole thing" stays a rejection.
NON_REJECTION_NO_PHRASES: tuple[str, ...] = (
    "no notes",
    "no note",
    "no special requests",
    "no special request",
    "no requests",
    "no request",
    "no preferences",
    "no preference",
    "no allergies",
    "no comments",
)

#: Markers that signal the caller is amending something, wherever they appear.
#: The relative modifiers ("earlier", "more", "another", ...) are corrections
#: even with no number attached: "yes but a bit later" is not an approval.
CORRECTION_MARKERS: tuple[str, ...] = (
    "actually",
    "wait",
    "change",
    "instead",
    "rather",
    "make it",
    "different",
    "but",
    "hold on",
    "sorry",
    "let me",
    "can we",
    "can you",
    "switch",
    "move it",
    "update",
    "earlier",
    "later",
    "sooner",
    "delay",
    "more",
    "fewer",
    "less",
    "bigger",
    "smaller",
    "another",
)

#: Markers that make an otherwise affirmative answer conditional. "Yes if we can
#: get a window seat" is a negotiation, not a confirmation of the readback.
CONDITIONAL_MARKERS: tuple[str, ...] = (
    "if",
    "unless",
    "depends",
    "as long as",
    "provided",
)

#: Markers that make the utterance a question. A caller who answers a readback
#: with a question ("sure, what did you say?") has not approved anything — and
#: because "right"/"correct" are yes-words, "is that right" must land here.
QUESTION_MARKERS: tuple[str, ...] = (
    "what",
    "when",
    "where",
    "who",
    "how",
    "why",
    "did you",
    "do you",
    "does",
    "was that",
    "is that",
    "are you",
)

#: Field keywords. Bare "am" is deliberately excluded (it collides with the verb
#: "am"); numeric times like "7 a.m." are caught by the digit rule instead.
FIELD_KEYWORDS: tuple[str, ...] = (
    "people",
    "person",
    "party of",
    "pm",
    "o'clock",
    "oclock",
    "name is",
    "phone",
    "number is",
    "guests",
    "seats",
    "table for",
    "under the name",
)

#: Spelled-out numbers, so "seven thirty" and "make it four" are corrections
#: even though they contain no digit characters.
NUMBER_WORDS: tuple[str, ...] = (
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
    "twenty",
    "thirty",
    "forty",
    "forty five",
    "fifty",
    "hundred",
    "half past",
    "quarter",
    "couple",
    "noon",
    "midnight",
)

#: Date words. A caller re-stating a day is proposing a change, not approving.
DATE_WORDS: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "today",
    "tomorrow",
    "tonight",
    "weekend",
)

_DIGIT_RE = re.compile(r"\d")
_NON_TOKEN_RE = re.compile(r"[^a-z0-9:']+")

#: Matches an affirmative-"no" phrase only as whole words separated by real
#: whitespace. A substring ``.replace()`` here was a false-approval bug: it
#: rewrote the "no problem" *inside* "No, problem with that time" and turned a
#: rejection into an approval. The rewrite runs on the raw lowered text, before
#: punctuation is stripped, so the comma is still there to block the match; the
#: stripped text is never re-scanned.
_AFFIRMATIVE_NO_RE = re.compile(
    r"\b(?:" + "|".join(phrase.replace(" ", r"\s+") for phrase in AFFIRMATIVE_NO_PHRASES) + r")\b"
)


def _normalize(utterance: str) -> str:
    """Lowercase, drop punctuation (keeping ``:`` and ``'``), collapse whitespace."""
    lowered = _AFFIRMATIVE_NO_RE.sub("yes", utterance.casefold())
    cleaned = _NON_TOKEN_RE.sub(" ", lowered)
    return " ".join(cleaned.split())


def _strip_leading_fillers(text: str) -> str:
    tokens = text.split()
    index = 0
    while index < len(tokens) and tokens[index] in LEADING_FILLERS:
        index += 1
    return " ".join(tokens[index:])


def _contains_phrase(text: str, phrase: str) -> bool:
    """Word-boundary containment, so "yes" does not match inside "yesterday"."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def _starts_with_phrase(text: str, phrase: str) -> bool:
    return text == phrase or text.startswith(f"{phrase} ")


def has_correction_signal(normalized: str) -> bool:
    """True when the utterance carries content that amends the readback.

    Digits cover numeric times ("7:30", "7 pm") and party sizes; spelled numbers
    and date words cover the rest. Exposed for tests and for logging *why* an
    utterance was not treated as approval.
    """
    if _DIGIT_RE.search(normalized):
        return True
    groups = (CORRECTION_MARKERS, FIELD_KEYWORDS, NUMBER_WORDS, DATE_WORDS)
    return any(_contains_phrase(normalized, phrase) for group in groups for phrase in group)


def is_non_rejection_no(normalized: str) -> bool:
    """True when the whole utterance is a "no <thing>" that declines nothing.

    Whole-utterance match on purpose. Containment would read "no notes, and
    cancel the whole thing" as a non-rejection, which is the one direction this
    must never fail in.
    """
    stripped = _strip_leading_fillers(normalized)
    return any(stripped == phrase for phrase in NON_REJECTION_NO_PHRASES)


def has_qualifier_signal(normalized: str) -> bool:
    """True when a yes-class opener is hedged by a condition or a question.

    "Yes if we can get a window seat" and "sure, what did you say?" both open
    like an approval and both mean the caller is still negotiating or has not
    heard the readback. Exposed for tests and for logging.
    """
    groups = (CONDITIONAL_MARKERS, QUESTION_MARKERS)
    return any(_contains_phrase(normalized, phrase) for group in groups for phrase in group)


def evaluate_confirmation(utterance: str) -> ConfirmationVerdict:
    """Classify a post-readback utterance. Pure; no session state involved.

    Order matters and is the safety argument:

    1. Any correction signal wins outright -> ``CORRECTION`` ("yes but make it 7").
    2. A whole-utterance "no <thing>" that declines nothing -> ``UNCLEAR``
       ("no notes"): not an approval, and not a refusal of the readback either.
    3. Otherwise a negation -> ``REJECTION`` (plain "no", "that's not right").
    4. Otherwise a yes-class opener (after leading fillers) -> ``APPROVED``,
       unless the same utterance carries a condition or a question, which makes
       it ``UNCLEAR`` ("yes if we can get a window seat").
    5. Otherwise ``UNCLEAR`` -> re-read the details and ask again.

    Only ``APPROVED`` may ever consume a pending confirmation.
    """
    normalized = _normalize(utterance)
    if not normalized:
        return ConfirmationVerdict.UNCLEAR

    if has_correction_signal(normalized):
        return ConfirmationVerdict.CORRECTION

    if is_non_rejection_no(normalized):
        return ConfirmationVerdict.UNCLEAR

    if any(_contains_phrase(normalized, phrase) for phrase in NEGATION_PHRASES):
        return ConfirmationVerdict.REJECTION

    opener = _strip_leading_fillers(normalized)
    if any(_starts_with_phrase(opener, phrase) for phrase in YES_PHRASES):
        if has_qualifier_signal(normalized):
            return ConfirmationVerdict.UNCLEAR
        return ConfirmationVerdict.APPROVED

    return ConfirmationVerdict.UNCLEAR


__all__ = [
    "AFFIRMATIVE_NO_PHRASES",
    "CONDITIONAL_MARKERS",
    "CORRECTION_MARKERS",
    "DATE_WORDS",
    "FIELD_KEYWORDS",
    "LEADING_FILLERS",
    "NEGATION_PHRASES",
    "NON_REJECTION_NO_PHRASES",
    "NUMBER_WORDS",
    "QUESTION_MARKERS",
    "YES_PHRASES",
    "ConfirmationOutcome",
    "ConfirmationStatus",
    "ConfirmationVerdict",
    "OperationFingerprint",
    "PendingKind",
    "PendingOperation",
    "evaluate_confirmation",
    "has_correction_signal",
    "has_qualifier_signal",
    "is_non_rejection_no",
]
