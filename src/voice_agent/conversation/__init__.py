"""Conversation core: session state, the confirmation machine, and the tool layer.

Framework-agnostic on purpose — nothing here imports Pipecat. CP4 wires
:data:`~voice_agent.conversation.tools.TOOL_DEFINITIONS` and
:data:`~voice_agent.conversation.tools.TOOL_HANDLERS` into the voice pipeline and
calls :func:`~voice_agent.conversation.state.SessionState.register_user_utterance`
on each user turn and
:func:`~voice_agent.conversation.state.SessionState.record_barge_in` on barge-in
(and *only* on barge-in).
"""

from voice_agent.conversation.confirmation import (
    ConfirmationOutcome,
    ConfirmationStatus,
    ConfirmationVerdict,
    PendingKind,
    PendingOperation,
    evaluate_confirmation,
)
from voice_agent.conversation.handoff import build_handoff_request, build_summary
from voice_agent.conversation.readback import readback_reached_caller
from voice_agent.conversation.state import DraftReservation, SessionState, new_session
from voice_agent.conversation.tools import (
    TOOL_DEFINITIONS,
    TOOL_HANDLERS,
    ToolResult,
    ToolStatus,
)

__all__ = [
    "TOOL_DEFINITIONS",
    "TOOL_HANDLERS",
    "ConfirmationOutcome",
    "ConfirmationStatus",
    "ConfirmationVerdict",
    "DraftReservation",
    "PendingKind",
    "PendingOperation",
    "SessionState",
    "ToolResult",
    "ToolStatus",
    "build_handoff_request",
    "build_summary",
    "evaluate_confirmation",
    "new_session",
    "readback_reached_caller",
]
