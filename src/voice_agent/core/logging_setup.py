"""structlog configuration + a boundary-logging decorator.

Console renderer for local dev (``log_format=console``), JSON lines for
deploy (``log_format=json``). Session/turn identifiers flow through
structlog contextvars (see :func:`bind_session`) so every log line emitted
during a session carries them automatically, without threading them through
every call signature.

``log_operation`` is a simplified version of a production boundary-logging
decorator (no queue machinery, no return-on-error semantics): it just times
the call, logs elapsed_ms, and on failure emits ``logger.exception`` with
truncated, PII-redacted params. Phone numbers must never reach a log line
raw — mask them with ``voice_agent.restaurant.mask_phone`` before logging,
or pass their parameter name via ``redact=`` here.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import structlog

from voice_agent.core.config import settings

P = ParamSpec("P")
R = TypeVar("R")


class _TeeStream:
    """Write to the console and to a log file at once, flushing every record.

    The app owns its log file rather than relying on shell redirection: piping a
    Python process through PowerShell's ``Tee-Object`` block-buffers the stream
    and repeatedly lost whole calls' worth of diagnostics. Flushing per record
    costs nothing at conversation rates and means a killed process still leaves a
    complete log.
    """

    def __init__(self, console: Any, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._console = console
        self._file = path.open("a", encoding="utf-8")
        # Loguru sinks fire from whichever thread logged, and aiortc and the
        # provider SDKs log off the event loop — so two records can interleave
        # mid-line without this.
        self._lock = threading.RLock()

    def write(self, data: str) -> int:
        with self._lock:
            self._console.write(data)
            self._file.write(data)
            self._file.flush()
        return len(data)

    def flush(self) -> None:
        with self._lock:
            self._console.flush()
            self._file.flush()


#: loguru has two levels structlog does not; both have an obvious home.
_LOGURU_LEVEL_ALIASES = {"trace": "debug", "success": "info"}


def _route_loguru_through_structlog(level: str) -> None:
    """Make Pipecat's loguru records structlog records, so there is one log.

    Pipecat logs through loguru. Left alone it writes its own format to stderr
    and nothing to our file, so provider failures — a refused LLM request, a
    websocket drop — reached the terminal but never ``logs/agent.log``: a caller
    reporting "it stopped answering" left no on-disk trace of why.

    Replacing loguru's sink rather than adding one means Pipecat's records get
    everything ours get: the same renderer on screen and in the file, one
    ``LOG_LEVEL``, JSON when deployed — and the bound contextvars, so a provider
    error carries the ``session_id`` of the call it broke.
    """
    try:
        from loguru import logger as loguru_logger
    except ImportError:  # pipecat absent (unit-test envs); nothing to route
        return

    def sink(message: Any) -> None:
        from voice_agent.restaurant import mask_pii_in_text

        record = message.record
        name = record["level"].name.lower()
        logger = structlog.get_logger(record["name"])
        # A custom or unknown loguru level would make getattr raise *inside a
        # sink*, where the failure is invisible; fall back by severity number.
        emit = getattr(logger, _LOGURU_LEVEL_ALIASES.get(name, name), None)
        if emit is None:
            emit = logger.error if record["level"].no >= 40 else logger.info
        # Carry the traceback across: a provider failure without its exception
        # is the one record worth having and the least useful to receive bare.
        # ``format_exc_info`` renders this; ``diagnose=False`` still keeps locals
        # (and therefore keys and caller data) out of it.
        exception = record["exception"]
        exc_info = (exception.type, exception.value, exception.traceback) if exception else None
        # Pipecat's own messages are third-party text we do not control, and at
        # DEBUG they carry prompts and transcripts. Mask before rendering so
        # routing pipecat in does not become a new way to leak caller data.
        emit(mask_pii_in_text(record["message"]), logger="pipecat", exc_info=exc_info)

    loguru_logger.remove()  # drop loguru's own stderr sink: structlog owns output now
    loguru_logger.add(sink, level=level, backtrace=False, diagnose=False)


#: Guards against a second call opening another file handle and stacking a
#: second loguru sink, which would duplicate every pipecat line. Tests and the
#: app's lifespan both call ``configure_logging``, so this is not theoretical.
_configured = False


def configure_logging() -> None:
    """Configure structlog once at process start. Idempotent."""
    global _configured
    if _configured:
        return
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    renderer = (
        structlog.processors.JSONRenderer()
        if settings.log_format == "json"
        else structlog.dev.ConsoleRenderer()
    )
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    factory: Any = structlog.PrintLoggerFactory()
    if settings.log_file:
        factory = structlog.PrintLoggerFactory(file=_TeeStream(sys.stdout, Path(settings.log_file)))
    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=factory,
        cache_logger_on_first_use=True,
    )
    # After structlog is configured, never before: the sink emits through it.
    _route_loguru_through_structlog(settings.log_level.upper())
    _configured = True


def bind_session(session_id: str) -> None:
    """Bind ``session_id`` to structlog contextvars for the current context."""
    structlog.contextvars.bind_contextvars(session_id=session_id)


def _truncate(value: Any, max_len: int = 200) -> str:
    try:
        text = repr(value)
    except Exception:
        return "<unreprable>"
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def _safe_params(
    args: tuple[Any, ...], kwargs: dict[str, Any], names: tuple[str, ...], redact: frozenset[str]
) -> dict[str, str]:
    out: dict[str, str] = {}
    for i, val in enumerate(args):
        name = names[i] if i < len(names) else f"args[{i}]"
        if name in ("self", "cls"):
            continue
        out[name] = "<redacted>" if name in redact else _truncate(val)
    for key, val in kwargs.items():
        out[key] = "<redacted>" if key in redact else _truncate(val)
    return out


def log_operation(
    event_name: str, *, log_on_success: bool = True, redact: Iterable[str] = ()
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Boundary logging: elapsed_ms always; params + traceback on error only."""
    redact_set = frozenset(redact)
    logger = structlog.get_logger()

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        try:
            param_names = tuple(inspect.signature(func).parameters.keys())
        except (TypeError, ValueError):
            param_names = ()

        if asyncio.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                started = time.perf_counter()
                try:
                    result = await func(*args, **kwargs)  # type: ignore[misc]
                    if log_on_success:
                        logger.info(
                            event_name, elapsed_ms=round((time.perf_counter() - started) * 1000, 3)
                        )
                    return result
                except Exception:
                    logger.exception(
                        event_name,
                        elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
                        params=_safe_params(args, kwargs, param_names, redact_set),
                    )
                    raise

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            started = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                if log_on_success:
                    logger.info(
                        event_name, elapsed_ms=round((time.perf_counter() - started) * 1000, 3)
                    )
                return result
            except Exception:
                logger.exception(
                    event_name,
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
                    params=_safe_params(args, kwargs, param_names, redact_set),
                )
                raise

        return sync_wrapper

    return decorator
