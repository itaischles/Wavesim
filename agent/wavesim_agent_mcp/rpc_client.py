"""XML-RPC client for the FreeCAD Agent bridge (``wavesim_gui/bridge.py``).

Every request carries the token; results come back as a JSON envelope
``{"ok": true, "result": ...}`` / ``{"ok": false, "error": ...}`` which this
client turns into a return value or a :class:`BridgeError`.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import xmlrpc.client
from typing import Any

#: Bridge protocol / scripting-API versions this server was written against.
EXPECTED_PROTOCOL = 1
EXPECTED_API_VERSION = 1


class BridgeError(Exception):
    """A call reached FreeCAD but failed (``error_type`` says how)."""

    def __init__(self, message: str, error_type: str = "BridgeError",
                 traceback_summary: list | None = None):
        super().__init__(message)
        self.error_type = error_type
        self.traceback_summary = traceback_summary or []


class BridgeUnavailable(BridgeError):
    """FreeCAD (or its Agent bridge) is not reachable."""


class _TimeoutTransport(xmlrpc.client.Transport):
    def __init__(self, timeout: float):
        super().__init__()
        self._timeout = timeout

    def make_connection(self, host):
        conn = http.client.HTTPConnection(host, timeout=self._timeout)
        self._connection = host, conn
        return conn


UNAVAILABLE_HINT = (
    "The FreeCAD Agent bridge is not reachable at {host}:{port}. Start FreeCAD "
    "(with the Wavesim workbench from the agent-bridge branch) and switch on "
    "Wavesim -> Agent Bridge On/Off (or enable auto-start in Wavesim -> "
    "Settings). Check that rpc_port/rpc_token in the agent config match the "
    "Settings dialog.")


class RpcClient:
    """Thread-safe client; one short-lived connection per request."""

    def __init__(self, host: str, port: int, token: str, timeout: float = 900.0):
        if host != "127.0.0.1":
            raise ValueError("The bridge is only reachable on 127.0.0.1.")
        self.host = host
        self.port = int(port)
        self.token = token
        self.timeout = float(timeout)
        self._checked = False
        self._lock = threading.Lock()

    def _proxy(self, timeout: float) -> xmlrpc.client.ServerProxy:
        return xmlrpc.client.ServerProxy(
            "http://{}:{}/RPC2".format(self.host, self.port),
            transport=_TimeoutTransport(timeout), allow_none=True)

    def _invoke(self, method: str, *args, timeout: float | None = None) -> Any:
        timeout = self.timeout if timeout is None else timeout
        try:
            raw = getattr(self._proxy(timeout + 15.0), method)(self.token, *args)
        except (ConnectionRefusedError, socket.gaierror, OSError) as exc:
            if isinstance(exc, socket.timeout):
                raise BridgeError("FreeCAD did not answer within {:.0f} s."
                                  .format(timeout), "Timeout")
            raise BridgeUnavailable(UNAVAILABLE_HINT.format(
                host=self.host, port=self.port)) from exc
        except xmlrpc.client.Fault as exc:
            raise BridgeError("Bridge fault: {}".format(exc.faultString),
                              "InternalError")
        except xmlrpc.client.ProtocolError as exc:
            raise BridgeUnavailable("Bridge protocol error: {}".format(exc))
        try:
            envelope = json.loads(raw)
        except (TypeError, ValueError):
            raise BridgeError("Malformed bridge reply.", "InternalError")
        if not envelope.get("ok"):
            raise BridgeError(envelope.get("error", "unknown error"),
                              envelope.get("error_type", "BridgeError"),
                              envelope.get("traceback_summary"))
        return envelope.get("result")

    # -- endpoints ------------------------------------------------------- #

    def info(self) -> dict:
        return self._invoke("bridge_info", timeout=10.0)

    def status(self) -> dict:
        return self._invoke("status", timeout=10.0)

    def cancel(self) -> dict:
        return self._invoke("cancel", timeout=10.0)

    def list_functions(self) -> list:
        return self._invoke("list_functions", timeout=30.0)

    def check_versions(self) -> dict:
        """Refuse a bridge whose protocol/API version this server does not know."""
        info = self.info()
        if info.get("protocol") != EXPECTED_PROTOCOL or \
                info.get("api_version") != EXPECTED_API_VERSION:
            raise BridgeError(
                "Version mismatch: the FreeCAD bridge speaks protocol {} / API {} "
                "but this MCP server expects protocol {} / API {}. Update the "
                "workbench (agent-bridge branch) or the harness so they match."
                .format(info.get("protocol"), info.get("api_version"),
                        EXPECTED_PROTOCOL, EXPECTED_API_VERSION), "VersionMismatch")
        self._checked = True
        return info

    def call(self, function: str, /, _timeout: float | None = None, **kwargs) -> Any:
        """Call a whitelisted API function; ``None`` arguments are dropped."""
        if not self._checked:
            self.check_versions()
        args = {k: v for k, v in kwargs.items() if v is not None}
        payload = json.dumps(args)
        if _timeout is None:
            return self._invoke("call", function, payload)
        return self._invoke("call", function, payload, float(_timeout), timeout=_timeout)
