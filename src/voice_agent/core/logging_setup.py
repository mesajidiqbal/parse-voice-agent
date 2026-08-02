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
import time
from collections.abc import Callable, Iterable
from typing import Any, ParamSpec, TypeVar

import structlog

from voice_agent.core.config import settings

P = ParamSpec("P")
R = TypeVar("R")


def configure_logging() -> None:
    """Configure structlog once at process start. Idempotent."""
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
    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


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
