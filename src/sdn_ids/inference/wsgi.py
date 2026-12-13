"""Production single-worker multi-thread WSGI runner and multi-process HMAC fail-fast guard."""

from __future__ import annotations

import os
import shlex
from typing import Any, Dict, Mapping, Optional

from sdn_ids.common.config import SDNIDSConfig

VALID_WSGI_SERVERS = ("auto", "gunicorn", "waitress")


def _parse_positive_worker_int(raw: str, source: str) -> int:
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid worker count in {source}: {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"Worker count in {source} must be >= 1, got {val}")
    return val


def detect_configured_worker_count(
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    """Inspect ``WEB_CONCURRENCY`` and ``GUNICORN_CMD_ARGS`` to determine process worker count."""
    env = os.environ if environ is None else environ
    workers = 1

    raw_web_conc = env.get("WEB_CONCURRENCY", "").strip()
    if raw_web_conc:
        workers = max(workers, _parse_positive_worker_int(raw_web_conc, "WEB_CONCURRENCY"))

    raw_cmd_args = env.get("GUNICORN_CMD_ARGS", "").strip()
    if raw_cmd_args:
        tokens = shlex.split(raw_cmd_args)
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if tok in ("-w", "--workers"):
                if idx + 1 >= len(tokens):
                    raise ValueError(f"Missing worker value after {tok} in GUNICORN_CMD_ARGS")
                workers = max(
                    workers,
                    _parse_positive_worker_int(tokens[idx + 1], f"GUNICORN_CMD_ARGS ({tok})"),
                )
                idx += 2
                continue
            if tok.startswith("--workers="):
                workers = max(
                    workers,
                    _parse_positive_worker_int(
                        tok.split("=", 1)[1], "GUNICORN_CMD_ARGS (--workers=)"
                    ),
                )
            elif tok.startswith("-w") and len(tok) > 2 and tok[2:].lstrip("+-").isdigit():
                workers = max(
                    workers,
                    _parse_positive_worker_int(tok[2:], "GUNICORN_CMD_ARGS (-w)"),
                )
            idx += 1

    return workers


def validate_single_worker_guard(
    config: SDNIDSConfig,
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    """Fail fast if multi-process WSGI workers are configured while ``auth_mode=='hmac'``."""
    workers = detect_configured_worker_count(environ)
    if (
        workers > 1
        and config.security.auth_mode == "hmac"
        and not config.inference.allow_unsafe_multi_worker
    ):
        raise RuntimeError(
            f"Refusing to start sdn-ids-ai with workers={workers} under auth_mode='hmac': "
            "multi-process workers split the in-memory HMAC replay-nonce cache, token-bucket "
            "rate limiter, and online PSI drift window. Use workers=1 with wsgi_threads>=4 "
            "(or explicitly set inference.allow_unsafe_multi_worker=true to override)."
        )
    return workers


def _run_gunicorn(app: Any, host: str, port: int, threads: int) -> None:
    from gunicorn.app.base import BaseApplication  # type: ignore[import-not-found]

    options: Dict[str, Any] = {
        "bind": f"{host}:{port}",
        "worker_class": "gthread",
        "workers": 1,
        "threads": int(threads),
        "accesslog": "-",
        "errorlog": "-",
    }

    class _StandaloneGunicornApp(BaseApplication):  # type: ignore[misc]
        def __init__(self, wsgi_app: Any, opts: Dict[str, Any]) -> None:
            self._wsgi_app = wsgi_app
            self._options = opts
            super().__init__()

        def load_config(self) -> None:
            for key, value in self._options.items():
                if key in self.cfg.settings and value is not None:
                    self.cfg.set(key.lower(), value)

        def load(self) -> Any:
            return self._wsgi_app

    _StandaloneGunicornApp(app, options).run()


def _run_waitress(app: Any, host: str, port: int, threads: int) -> None:
    from waitress import serve  # type: ignore[import-not-found]

    serve(app, host=host, port=int(port), threads=int(threads))


def serve_production(
    app: Any,
    config: SDNIDSConfig,
    server: Optional[str] = None,
) -> None:
    """Serve ``app`` under single-worker multi-thread Gunicorn (POSIX) or Waitress (cross-platform)."""
    validate_single_worker_guard(config)
    selected = (
        config.inference.wsgi_server if server is None else str(server)
    ).strip().lower() or "auto"
    if selected not in VALID_WSGI_SERVERS:
        raise ValueError(
            f"Invalid WSGI server {selected!r}; expected one of {VALID_WSGI_SERVERS}"
        )

    host = config.inference.host
    port = config.inference.port
    threads = config.inference.wsgi_threads

    if selected == "gunicorn":
        _run_gunicorn(app, host, port, threads)
        return

    if selected == "waitress":
        _run_waitress(app, host, port, threads)
        return

    # selected == "auto"
    if os.name == "posix":
        try:
            _run_gunicorn(app, host, port, threads)
            return
        except ImportError:
            pass

    try:
        _run_waitress(app, host, port, threads)
    except ImportError as exc:
        raise RuntimeError(
            "Production WSGI server not installed; install 'sdn-ids[wsgi]' (gunicorn / waitress)"
        ) from exc


__all__ = [
    "VALID_WSGI_SERVERS",
    "detect_configured_worker_count",
    "serve_production",
    "validate_single_worker_guard",
]
