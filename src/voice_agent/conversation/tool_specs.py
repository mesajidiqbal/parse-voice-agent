"""Tool argument models + framework-agnostic JSON-schema definitions.

Split out of :mod:`voice_agent.conversation.tools` so the handler logic stays
readable; ``tools.py`` re-exports :data:`TOOL_DEFINITIONS` as the brief
specifies. Nothing here imports Pipecat — CP4 adapts these plain dicts to
Pipecat's schema class.

Two deliberate choices in the schemas:

* **No ``confirmed`` argument anywhere.** The LLM cannot assert that the caller
  agreed; only :mod:`voice_agent.conversation.state` can decide that, from the
  caller's own post-readback words.
* ``party_size`` is bounded at 40 rather than the API's 8. A party of nine is a
  *conversational* outcome (offer a human), not a schema violation — clamping it
  here would turn it into an unhelpful "invalid argument".
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Upper bound for the party_size *argument*. The restaurant profile decides
#: what is actually bookable; anything above it routes to a handoff offer.
MAX_ARG_PARTY_SIZE = 40


class _ToolArgs(BaseModel):
    """Base: ignore unknown keys so a chatty LLM cannot fail a call on a typo."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class CheckAvailabilityArgs(_ToolArgs):
    date: str
    party_size: int = Field(ge=1, le=MAX_ARG_PARTY_SIZE)
    time: str | None = None
    list_day: bool = False


class CreateReservationArgs(_ToolArgs):
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=3, max_length=40)
    date: str
    time: str
    party_size: int = Field(ge=1, le=MAX_ARG_PARTY_SIZE)
    notes: str | None = None


class FindReservationArgs(_ToolArgs):
    phone: str | None = None
    confirmation_code: str | None = None
    selection_index: int | None = Field(default=None, ge=1)


class ModifyReservationArgs(_ToolArgs):
    date: str | None = None
    time: str | None = None
    party_size: int | None = Field(default=None, ge=1, le=MAX_ARG_PARTY_SIZE)
    notes: str | None = None


class CancelReservationArgs(_ToolArgs):
    """No arguments: cancel always targets the reservation already selected."""


class RequestHandoffArgs(_ToolArgs):
    reason: str = Field(min_length=3, max_length=200)


_CONFIRMATION_NOTE = (
    "You cannot confirm on the caller's behalf. Call this tool once to get a "
    "readback, speak the readback verbatim, and call it again with the SAME "
    "arguments after the caller responds. The system decides from the caller's "
    "own words whether that response was an approval."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "check_availability",
        "description": (
            "Check whether Luma Bistro has a table. Give a specific time when the caller "
            "named one. Omit the time to be told what to ask next, or set list_day=true "
            "when the caller explicitly wants to hear what is open that day. Results always "
            "come from the live reservation system; never invent times."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "ISO date (YYYY-MM-DD), or 'today'/'tomorrow'/a weekday name.",
                },
                "time": {
                    "type": "string",
                    "description": "24h HH:MM, or '7pm'/'7:30 pm'. Omit if the caller has not said one.",
                },
                "party_size": {"type": "integer", "description": "Number of guests."},
                "list_day": {
                    "type": "boolean",
                    "description": "True only when the caller wants every open time for that date.",
                },
            },
            "required": ["date", "party_size"],
        },
    },
    {
        "name": "create_reservation",
        "description": (
            "Book a new reservation. " + _CONFIRMATION_NOTE + " Collect name, phone, date, "
            "time and party size before calling."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name the table is under."},
                "phone": {
                    "type": "string",
                    "description": "Caller's phone number, digits as spoken.",
                },
                "date": {
                    "type": "string",
                    "description": "ISO date (YYYY-MM-DD), or 'today'/'tomorrow'/a weekday name.",
                },
                "time": {"type": "string", "description": "24h HH:MM, or '7pm'/'7:30 pm'."},
                "party_size": {"type": "integer", "description": "Number of guests."},
                "notes": {"type": "string", "description": "Optional special request."},
            },
            "required": ["name", "phone", "date", "time", "party_size"],
        },
    },
    {
        "name": "find_reservation",
        "description": (
            "Look up an existing reservation by phone number or confirmation code before "
            "modifying or cancelling it. If several match, read the choices back and call "
            "this again with selection_index (1 = the first one read out) or the "
            "confirmation_code the caller picks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phone": {"type": "string", "description": "Caller's phone number."},
                "confirmation_code": {
                    "type": "string",
                    "description": "Confirmation code such as LUMA-4821.",
                },
                "selection_index": {
                    "type": "integer",
                    "description": "1-based choice from the candidates just read back.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "modify_reservation",
        "description": (
            "Change the selected reservation. Call find_reservation first. Send only the "
            "fields that change. " + _CONFIRMATION_NOTE
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "New ISO date, if it changes."},
                "time": {"type": "string", "description": "New time (24h HH:MM), if it changes."},
                "party_size": {"type": "integer", "description": "New guest count, if it changes."},
                "notes": {"type": "string", "description": "New special request, if it changes."},
            },
            "required": [],
        },
    },
    {
        "name": "cancel_reservation",
        "description": (
            "Cancel the selected reservation. Call find_reservation first. " + _CONFIRMATION_NOTE
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "request_handoff",
        "description": (
            "Hand the caller to a human. Use for parties above the standard maximum, "
            "repeated system failures, or anything outside booking, changing and "
            "cancelling. Only claim the transfer is arranged if this tool says it was."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Short reason, e.g. 'party of 12' or 'booking system errors'.",
                }
            },
            "required": ["reason"],
        },
    },
]

__all__ = [
    "MAX_ARG_PARTY_SIZE",
    "TOOL_DEFINITIONS",
    "CancelReservationArgs",
    "CheckAvailabilityArgs",
    "CreateReservationArgs",
    "FindReservationArgs",
    "ModifyReservationArgs",
    "RequestHandoffArgs",
]
