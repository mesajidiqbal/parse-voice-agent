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

The one place that asymmetry needed a second axis is a **pending cancel**, where
the caller's approval is naturally spoken with the same verb as a refusal: "yes,
cancel it", "cancel that", "go ahead and cancel the reservation". Read without
knowing what is pending, those are the words for *don't do it*. So
:func:`evaluate_confirmation` takes the :class:`PendingKind` it is judging
against — see :data:`CANCEL_ACTION_PHRASES`. The function stays pure: the kind is
an argument, never session state, and CREATE/MODIFY behave exactly as before.
"""

from __future__ import annotations

import re
import uuid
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

    ``readback_id`` is minted here, once per proposal, and is the *only* handle
    the speech pipeline is given on this operation. It is stamped onto bot
    speech when that speech is authored, and the delivery tap hands it back
    rather than consulting the session's current state — so a filler, a greeting
    or a retried TTS request written before this proposal existed cannot be read
    as its readback however late its audio finishes playing. A re-proposal
    (after a correction, or after a barge-in) mints a new one, which is what
    stops speech in flight for the old readback from delivering the new one.

    ``spoken_readback`` accumulates the text of that speech as it plays out, and
    ``readback_delivered`` records that enough of the details have reached the
    caller to count — :func:`~voice_agent.conversation.readback.readback_reached_caller`
    decides, from the readback's own values, which is why one content-free
    opening sentence cannot arm it. Together they are the difference between
    "the caller cut in before hearing the details" and "the caller answered over
    the tail of a sentence they had already heard", and only the first of those
    may throw the confirmation away — see
    :meth:`~voice_agent.conversation.state.SessionState.record_barge_in` and
    :class:`~voice_agent.pipeline.session_wiring.BotSpeechGate`.
    """

    kind: PendingKind
    fingerprint: OperationFingerprint
    readback: dict[str, Any] = field(default_factory=dict)
    generation: int = 0
    idempotency_key: str | None = None
    status: ConfirmationStatus = ConfirmationStatus.PROPOSED
    readback_delivered: bool = False
    readback_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    spoken_readback: str = ""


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

#: Approval phrases that mean assent *wherever* they appear. Matched at the start
#: of the filler-stripped utterance, so "I'd rather not, yes I'm sure" cannot
#: sneak through on a trailing "yes", and — within
#: :data:`SHORT_APPROVAL_MAX_TOKENS` — anywhere in the sentence, because "coming
#: from the airport so yes" is an approval no start-anchored rule can reach.
#:
#: Every entry here has to survive that second, unanchored reading. Bare
#: adjectives do not: "right", "fine", "great", "perfect" and "exactly" are
#: ordinary words that turn up inside ordinary noun phrases, and while they were
#: in this tuple "the right table is outside" and "fine dining sounds expensive"
#: booked tables. They live in :data:`ASSENT_ADJECTIVES` instead, where they only
#: count as the whole answer.
YES_PHRASES: tuple[str, ...] = (
    "yes",
    "yeah",
    "yep",
    "yup",
    "yah",
    "ya",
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
    "please do",
    "book it",
    "do it",
    "lock it in",
    "affirmative",
    "okay",
    "ok",
    "alright",
    "all right",
)

#: Words that are assent only when they *are* the answer. "Perfect." approves;
#: "for me that is perfect" approves; "fine dining sounds expensive" does not.
#: The difference is enforced by :data:`_WHOLE_UTTERANCE_ASSENT_RE`, which has to
#: match the entire filler-stripped utterance — there is no containment rule for
#: anything in this tuple.
ASSENT_ADJECTIVES: tuple[str, ...] = (
    "good",
    "great",
    "fine",
    "right",
    "correct",
    "perfect",
    "exactly",
    "okay",
    "ok",
    "lovely",
)

#: Rejection markers. ``not`` is included on purpose ("that's not right").
#: ``cancel that`` is a refusal *of a booking being proposed* — and, during a
#: pending cancel, the caller's way of approving one. :data:`CANCEL_ACTION_PHRASES`
#: is the only thing that unpicks that, and only for ``PendingKind.CANCEL``.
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

#: Phrases that *name the cancel action*, i.e. that ask for the very thing a
#: pending cancel would do. During ``PendingKind.CANCEL`` — and only then — these
#: are approval rather than refusal, because that is what the words mean when the
#: standing question is "shall I cancel it?": "yes, cancel it", "cancel that",
#: "go ahead and cancel the reservation" (live call 2026-08-02, where the caller
#: believed they had approved the cancellation and the agent asked again).
#:
#: Every phrase names an object. A bare "cancel" is deliberately absent: on its
#: own it is as likely to be "cancel [what you are about to do]" as "cancel [the
#: booking]", and the whole point of this module is to not guess in that
#: direction. The phrase being present is also not sufficient — see
#: :func:`evaluate_confirmation`, which re-scans the utterance with these phrases
#: removed and still refuses on any *other* negation ("no, don't cancel it"), and
#: refuses outright when the object turns out to be the conversation rather than
#: the booking (:data:`CONVERSATIONAL_OBJECTS`).
CANCEL_ACTION_PHRASES: tuple[str, ...] = (
    "cancel it",
    "cancel that",
    "cancel this",
    "cancel the reservation",
    "cancel the booking",
    "cancel the table",
    "cancel my reservation",
    "cancel my booking",
    "cancel my table",
)

#: Object nouns that make a "cancel ..." request about the *conversation*, not
#: about the reservation. "Cancel this" was matched wherever it appeared, so
#: "cancel this call", "cancel this conversation" and "cancel this request" —
#: the natural way to ask an agent to stop, and doubly natural while it is
#: asking "shall I cancel it?" — deleted the caller's booking. Both reviewers
#: found it; it is the one direction this module must never fail in.
#:
#: Naming the conversation is decisive on its own: it is checked before the
#: cancel-action carve-out and lands on ``REJECTION``, because a caller asking to
#: abandon the exchange has refused the cancellation whatever else they said.
CONVERSATIONAL_OBJECTS: tuple[str, ...] = (
    "call",
    "conversation",
    "request",
    "chat",
    "line",
)

#: Longest utterance (in tokens) that may be read as approval on a yes-phrase
#: appearing anywhere rather than at the start. "Coming from the airport so yes"
#: is an approval no start-anchored rule can reach; past this length the
#: start-anchored rule is the only one that applies, so a trailing "yes" cannot
#: rescue a sentence that opened as something else.
#:
#: The unanchored reading is now restricted to :data:`YES_PHRASES`, every member
#: of which is unambiguous on its own. Utterances that assent without containing
#: one — "that's fine", "sounds right to me" — go through
#: :data:`_WHOLE_UTTERANCE_ASSENT_RE` instead, which must match the whole thing.
#: The two together are what "the short-utterance path matches assent patterns,
#: not any occurrence of a yes-word" means.
SHORT_APPROVAL_MAX_TOKENS = 6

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

#: Whole-word match for any cancel-action phrase. Alternatives are ordered
#: longest first so "cancel my booking" is consumed whole rather than leaving a
#: "booking" behind that a shorter alternative had already matched past.
_CANCEL_ACTION_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(phrase) for phrase in sorted(CANCEL_ACTION_PHRASES, key=len, reverse=True))
    + r")(?!\w)"
)

#: "cancel [this|that|the|my|our] <conversational noun>", with the determiner
#: optional so "cancel the call" is caught alongside "cancel this call".
_CONVERSATIONAL_CANCEL_RE = re.compile(
    r"(?<!\w)cancel(?:\s+(?:this|that|the|my|our|it))?\s+(?:"
    + "|".join(re.escape(noun) for noun in CONVERSATIONAL_OBJECTS)
    + r")s?(?!\w)"
)

#: The whole-utterance assent patterns. Anchored at both ends on purpose: this is
#: the rule that lets "that's fine" and "sounds right to me" through without
#: letting "the right table is outside" through, and the only thing separating
#: them is that one of them is the entire answer.
_ASSENT_SUBJECTS = (
    r"(?:that's|thats|that is|that|this is|this|it's|its|it is|it|they're|they are|all of that)"
)
_ASSENT_LINKS = r"(?:sounds|sound|looks|look|seems|seem|is|are|works|work)"
_ASSENT_TAIL = r"(?:\s+(?:to|by|for|with)\s+me)?(?:\s+(?:then|please|thanks|thank you))?"
_WHOLE_UTTERANCE_ASSENT_RE = re.compile(
    rf"(?:for me\s+)?(?:{_ASSENT_SUBJECTS}\s+)?(?:{_ASSENT_LINKS}\s+)?(?:all\s+)?"
    rf"(?:{'|'.join(re.escape(word) for word in ASSENT_ADJECTIVES)}){_ASSENT_TAIL}"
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


def has_negation_signal(normalized: str) -> bool:
    """True when the utterance carries a refusal marker. Exposed for tests/logging."""
    return any(_contains_phrase(normalized, phrase) for phrase in NEGATION_PHRASES)


def names_cancel_action(normalized: str) -> bool:
    """True when the utterance asks, in words, for a cancellation.

    Only meaningful against a pending ``CANCEL``; see
    :data:`CANCEL_ACTION_PHRASES`.
    """
    return _CANCEL_ACTION_RE.search(normalized) is not None


def names_conversational_object(normalized: str) -> bool:
    """True when the thing the caller asked to cancel is the exchange, not the booking.

    "Cancel this call" / "cancel this conversation" / "cancel this request" are
    how a caller asks an agent to stop. Read as approval of a pending cancel —
    which is what matching on "cancel this" alone did — they delete a
    reservation the caller was trying to keep. See :data:`CONVERSATIONAL_OBJECTS`.
    """
    return _CONVERSATIONAL_CANCEL_RE.search(normalized) is not None


def _without_cancel_action(normalized: str) -> str:
    """The utterance with every cancel-action phrase removed.

    What is left is scanned for negation, so "cancel it" reads as approval while
    "no, don't cancel it" still reads as the refusal it is — the removed phrase
    cannot launder the "no" and the "dont" around it.
    """
    return " ".join(_CANCEL_ACTION_RE.sub(" ", normalized).split())


def has_qualifier_signal(normalized: str) -> bool:
    """True when a yes-class opener is hedged by a condition or a question.

    "Yes if we can get a window seat" and "sure, what did you say?" both open
    like an approval and both mean the caller is still negotiating or has not
    heard the readback. Exposed for tests and for logging.
    """
    groups = (CONDITIONAL_MARKERS, QUESTION_MARKERS)
    return any(_contains_phrase(normalized, phrase) for group in groups for phrase in group)


def is_whole_utterance_assent(normalized: str) -> bool:
    """True when the entire answer is an assent phrase built on an adjective.

    "That's fine", "sounds right to me", "for me that is perfect", bare
    "perfect" — the ordinary spoken approvals the start-anchored rule cannot see.
    Both ends are anchored, which is the whole safety argument: "the right table
    is outside" and "fine dining sounds expensive" use the same adjectives and
    match nothing.
    """
    return _WHOLE_UTTERANCE_ASSENT_RE.fullmatch(_strip_leading_fillers(normalized)) is not None


def _is_short_assent(normalized: str) -> bool:
    """True when a short utterance is an approval that does not open with one.

    Two routes, and neither is "contains a yes-word": an *unambiguous* phrase
    from :data:`YES_PHRASES` anywhere in a short sentence ("coming from the
    airport so yes"), or a whole-utterance assent pattern. Length guards the
    first — within :data:`SHORT_APPROVAL_MAX_TOKENS` there is no room for the yes
    to be a subordinate clause of something else. Callers must have excluded
    correction, negation and qualifier signals first;
    :func:`evaluate_confirmation` reaches this only after all three have returned.
    """
    if len(normalized.split()) > SHORT_APPROVAL_MAX_TOKENS:
        return False
    if any(_contains_phrase(normalized, phrase) for phrase in YES_PHRASES):
        return True
    return is_whole_utterance_assent(normalized)


def evaluate_confirmation(utterance: str, kind: PendingKind | None = None) -> ConfirmationVerdict:
    """Classify a post-readback utterance. Pure; no session state involved.

    ``kind`` is the operation the caller is being asked about. It is an argument
    rather than a lookup so the function stays testable in isolation; ``None``
    means "judge the words alone" and behaves exactly like ``CREATE``/``MODIFY``.

    Order matters and is the safety argument:

    1. Any correction signal wins outright -> ``CORRECTION`` ("yes but make it 7").
    2. A whole-utterance "no <thing>" that declines nothing -> ``UNCLEAR``
       ("no notes"): not an approval, and not a refusal of the readback either.
    3. For a pending ``CANCEL`` only:

       a. an utterance whose cancel *object* is the exchange -> ``REJECTION``
          ("cancel this call"). Checked first in this branch, because the words
          that name the booking are a prefix of the words that name the
          conversation.
       b. otherwise an utterance that names the cancel action -> ``APPROVED``
          ("cancel it", "yes, cancel that"), but only once the same utterance
          minus that phrase is scanned again and carries no other negation
          ("no, don't cancel it" stays ``REJECTION``) and no qualifier.

    4. Otherwise a negation -> ``REJECTION`` (plain "no", "that's not right").
    5. Otherwise a yes-class opener (after leading fillers) -> ``APPROVED``,
       unless the same utterance carries a condition or a question, which makes
       it ``UNCLEAR`` ("yes if we can get a window seat").
    6. Otherwise a short utterance that either carries an unambiguous phrase from
       :data:`YES_PHRASES` or *is* an assent pattern -> ``APPROVED`` ("that's
       fine"); everything above has already excluded correction, negation and
       qualifier signals by this point. A bare adjective inside a noun phrase is
       not enough — see :func:`is_whole_utterance_assent`.
    7. Otherwise ``UNCLEAR`` -> ask one short closed question.

    Only ``APPROVED`` may ever consume a pending confirmation.
    """
    normalized = _normalize(utterance)
    if not normalized:
        return ConfirmationVerdict.UNCLEAR

    if has_correction_signal(normalized):
        return ConfirmationVerdict.CORRECTION

    if is_non_rejection_no(normalized):
        return ConfirmationVerdict.UNCLEAR

    if kind is PendingKind.CANCEL:
        if names_conversational_object(normalized):
            return ConfirmationVerdict.REJECTION
        if names_cancel_action(normalized):
            if has_negation_signal(_without_cancel_action(normalized)):
                return ConfirmationVerdict.REJECTION
            if has_qualifier_signal(normalized):
                return ConfirmationVerdict.UNCLEAR
            return ConfirmationVerdict.APPROVED

    if has_negation_signal(normalized):
        return ConfirmationVerdict.REJECTION

    # A condition or a question hedges every route below, start-anchored or not.
    if has_qualifier_signal(normalized):
        return ConfirmationVerdict.UNCLEAR

    opener = _strip_leading_fillers(normalized)
    if any(_starts_with_phrase(opener, phrase) for phrase in YES_PHRASES):
        return ConfirmationVerdict.APPROVED

    if _is_short_assent(normalized):
        return ConfirmationVerdict.APPROVED

    return ConfirmationVerdict.UNCLEAR


def has_question_signal(utterance: str) -> bool:
    """True when the caller asked something rather than answering.

    Lets the tool layer tell an UNCLEAR verdict that is a *question* ("is that
    the window table?") from one that is merely not a yes ("no notes"). Both keep
    the confirmation standing; only the first should make the agent answer before
    it asks again, and barking "yes or no?" at a caller who asked a fair question
    is what the re-review objected to. Takes the raw utterance because a question
    mark is a signal in its own right and normalization strips it.
    """
    if "?" in utterance:
        return True
    return any(_contains_phrase(_normalize(utterance), marker) for marker in QUESTION_MARKERS)


__all__ = [
    "AFFIRMATIVE_NO_PHRASES",
    "ASSENT_ADJECTIVES",
    "CANCEL_ACTION_PHRASES",
    "CONDITIONAL_MARKERS",
    "CONVERSATIONAL_OBJECTS",
    "CORRECTION_MARKERS",
    "DATE_WORDS",
    "FIELD_KEYWORDS",
    "LEADING_FILLERS",
    "NEGATION_PHRASES",
    "NON_REJECTION_NO_PHRASES",
    "NUMBER_WORDS",
    "QUESTION_MARKERS",
    "SHORT_APPROVAL_MAX_TOKENS",
    "YES_PHRASES",
    "ConfirmationOutcome",
    "ConfirmationStatus",
    "ConfirmationVerdict",
    "OperationFingerprint",
    "PendingKind",
    "PendingOperation",
    "evaluate_confirmation",
    "has_correction_signal",
    "has_negation_signal",
    "has_qualifier_signal",
    "has_question_signal",
    "is_non_rejection_no",
    "is_whole_utterance_assent",
    "names_cancel_action",
    "names_conversational_object",
]
