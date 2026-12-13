"""Read-only stdlib HTTP server exposing Prometheus ``/metrics`` for the OpenFlow controller."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, Optional
from urllib.parse import urlsplit

from sdn_ids import __version__
from sdn_ids.common.metrics import PROMETHEUS_CONTENT_TYPE, MetricsRegistry


class _ThreadingMetricsHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ControllerMetricsServer:
    """Strictly read-only ``ThreadingHTTPServer`` serving ``GET /metrics`` and ``GET /healthz``."""

    def __init__(
        self,
        registry: MetricsRegistry,
        host: str = "127.0.0.1",
        port: int = 9108,
    ) -> None:
        self.registry = registry
        self.host = host
        self.port = int(port)
        self._httpd: Optional[_ThreadingMetricsHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def running(self) -> bool:
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    def _build_handler_class(self) -> Any:
        registry = self.registry

        class _ReadOnlyMetricsHandler(BaseHTTPRequestHandler):
            timeout = 5.0

            def setup(self) -> None:
                super().setup()
                self.connection.settimeout(5.0)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self,
                status_code: int,
                content_type: str,
                payload: bytes,
                extra_headers: Optional[dict] = None,
            ) -> None:
                self.send_response(status_code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                if extra_headers:
                    for h_k, h_v in extra_headers.items():
                        self.send_header(h_k, h_v)
                self.end_headers()
                self.wfile.write(payload)

            def _reject_method_not_allowed(self) -> None:
                body = json.dumps(
                    {"status": "error", "message": "Method Not Allowed (read-only metrics endpoint)"}
                ).encode("utf-8")
                self._send_bytes(
                    405,
                    "application/json",
                    body,
                    extra_headers={"Allow": "GET"},
                )

            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                if path == "/metrics":
                    text = registry.render_prometheus().encode("utf-8")
                    self._send_bytes(200, PROMETHEUS_CONTENT_TYPE, text)
                    return
                if path == "/healthz":
                    body = json.dumps(
                        {"status": "ok", "version": __version__}
                    ).encode("utf-8")
                    self._send_bytes(200, "application/json", body)
                    return
                not_found = json.dumps(
                    {"status": "error", "message": "Not Found"}
                ).encode("utf-8")
                self._send_bytes(404, "application/json", not_found)

            def do_POST(self) -> None:
                self._reject_method_not_allowed()

            def do_PUT(self) -> None:
                self._reject_method_not_allowed()

            def do_DELETE(self) -> None:
                self._reject_method_not_allowed()

            def do_PATCH(self) -> None:
                self._reject_method_not_allowed()

        return _ReadOnlyMetricsHandler

    def start(self) -> int:
        """Bind socket and launch background daemon server thread; returns bound TCP port."""
        if self.running:
            return self.bound_port
        handler_cls = self._build_handler_class()
        self._httpd = _ThreadingMetricsHTTPServer((self.host, self.port), handler_cls)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="sdn-ids-controller-metrics",
            daemon=True,
        )
        self._thread.start()
        return self.bound_port

    def stop(self) -> None:
        """Gracefully shut down the HTTP listener and close the socket."""
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


__all__ = ["ControllerMetricsServer"]
