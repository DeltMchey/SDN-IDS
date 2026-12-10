"""Structured logging and sensitive-field redaction utilities."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import re
import sys
from typing import Any, Dict, Mapping, Optional, Tuple

REDACTED_VALUE = "***REDACTED***"

SENSITIVE_KEYWORDS: Tuple[str, ...] = (
    "secret",
    "token",
    "signature",
    "authorization",
    "x-sdn-ids-sig",
)

# Standard LogRecord attributes that should not be emitted as extra fields
_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)

_SENSITIVE_PAIR_RE = re.compile(
    r"(?i)"
    r"([\"']?(?:[a-z0-9_.-]*(?:secret|token|signature|authorization|x-sdn-ids-sig)[a-z0-9_.-]*)[\"']?)"
    r"(\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
)

_AUTH_SCHEME_RE = re.compile(
    r"(?i)\b(Bearer|Basic)(\s+)([^\s,;\"'}\]]+)"
)


def _is_sensitive_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    lowered = key.lower()
    return any(keyword in lowered for keyword in SENSITIVE_KEYWORDS)


def redact_text(text: str) -> str:
    """Redact sensitive key=value pairs and Bearer/Basic auth tokens inside log strings."""
    redacted = _AUTH_SCHEME_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{REDACTED_VALUE}", text
    )
    return _SENSITIVE_PAIR_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{REDACTED_VALUE}", redacted
    )


def redact_value(value: Any) -> Any:
    """Recursively redact sensitive keys/values in mappings, sequences, and strings."""
    if isinstance(value, Mapping):
        sanitized: Dict[Any, Any] = {}
        for k, v in value.items():
            if _is_sensitive_key(k):
                sanitized[k] = REDACTED_VALUE
            else:
                sanitized[k] = redact_value(v)
        return sanitized
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, str):
        return redact_text(value)
    return value


class SensitiveRedactionFilter(logging.Filter):
    """Logging filter that redacts sensitive secrets, tokens, and signatures."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            if isinstance(record.args, Mapping):
                record.args = redact_value(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_value(arg) for arg in record.args)
            if isinstance(record.msg, str):
                try:
                    rendered = record.getMessage()
                except Exception:
                    rendered = record.msg
                record.msg = redact_text(rendered)
                record.args = None
        elif isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        elif isinstance(record.msg, Mapping):
            record.msg = redact_value(record.msg)

        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)

        for attr_name in list(record.__dict__.keys()):
            if attr_name in _STANDARD_RECORD_ATTRS:
                continue
            if _is_sensitive_key(attr_name):
                record.__dict__[attr_name] = REDACTED_VALUE
            else:
                record.__dict__[attr_name] = redact_value(record.__dict__[attr_name])
        return True


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log formatter preserving UTC timestamp and extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        for attr_name, attr_val in record.__dict__.items():
            if attr_name in _STANDARD_RECORD_ATTRS:
                continue
            if _is_sensitive_key(attr_name):
                payload[attr_name] = REDACTED_VALUE
            else:
                payload[attr_name] = redact_value(attr_val)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        elif record.exc_text:
            payload["exception"] = redact_text(record.exc_text)
        return json.dumps(payload, ensure_ascii=False, default=str)


class RedactingTextFormatter(logging.Formatter):
    """Text log formatter that also redacts formatted exception tracebacks."""

    def formatException(self, ei: Any) -> str:
        return redact_text(super().formatException(ei))


def configure_logging(
    level: str = "INFO",
    fmt: str = "json",
    logger_name: Optional[str] = None,
    stream: Optional[Any] = None,
) -> logging.Logger:
    """Configure a structured logger with ``SensitiveRedactionFilter`` attached."""
    level_upper = level.upper() if isinstance(level, str) else ""
    if level_upper not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ValueError(f"Unsupported log level: {level!r}")
    fmt_lower = fmt.lower() if isinstance(fmt, str) else ""
    if fmt_lower not in ("json", "text"):
        raise ValueError(f"Unsupported log format: {fmt!r}")

    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, level_upper))

    target_stream = sys.stdout if stream is None else stream
    handler = logging.StreamHandler(target_stream)
    handler.setLevel(getattr(logging, level_upper))
    if fmt_lower == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            RedactingTextFormatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
    handler.addFilter(SensitiveRedactionFilter())

    # Replace existing handlers on this logger to avoid duplicate emission
    logger.handlers = [handler]
    if logger_name is not None:
        logger.propagate = False
    return logger
