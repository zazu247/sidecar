"""
Clients for the HOAH MCP tool.

    StdioHoahClient(["python", "scripts/hoah_server.py"])   # any MCP stdio server with a HOAH tool
    InProcessHoahClient()                                    # this repo's server, no subprocess

Both return the tool's JSON payload (contract.py); parse it with
contract.parse_response. The stdio client does the MCP handshake
(initialize, notifications/initialized, tools/list) once, checks that the
server offers a tool named HOAH, then sends tools/call per situation. It works
on Windows too: replies are read on a thread, not with select().
"""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import threading
from typing import Any, Dict, List, Optional, Sequence, Union

from .contract import TOOL_NAME, HoahError, tool_payload

CLIENT_INFO = {"name": "sidecar-match", "version": "1.0.0"}
PROTOCOL_VERSION = "2025-06-18"


def split_cmd(cmd: str) -> List[str]:
    """Split a command line; on Windows keep backslashes in paths."""
    if os.name != "nt":
        return shlex.split(cmd)
    return [t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'" else t
            for t in shlex.split(cmd, posix=False)]


class InProcessHoahClient:
    """Calls a HoahServer's request handler directly (same code path as stdio)."""

    id = "hoah-inprocess"

    def __init__(self, server=None):
        if server is None:
            from .server import HoahServer
            server = HoahServer()
        self.server = server
        self._n = 0

    def _rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self._n += 1
        resp = self.server.handle({"jsonrpc": "2.0", "id": self._n, "method": method, "params": params})
        if "error" in resp:
            raise HoahError(f"HOAH {method}: {resp['error'].get('message')}")
        return resp["result"]

    def call(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.call_tool(TOOL_NAME, args)

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return tool_payload(self._rpc("tools/call", {"name": name, "arguments": args}))

    def close(self) -> None:
        pass


class StdioHoahClient:
    """Starts an MCP server process and talks newline-delimited JSON-RPC to it."""

    def __init__(self, cmd: Union[str, Sequence[str]], timeout: float = 30.0, cwd: Optional[str] = None,
                 env: Optional[Dict[str, str]] = None):
        self.cmd: List[str] = split_cmd(cmd) if isinstance(cmd, str) else list(cmd)
        self.id = "hoah-stdio:" + " ".join(self.cmd)
        self.timeout = timeout
        self._n = 0
        try:
            self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, cwd=cwd, env=env,
                                         text=True, encoding="utf-8", bufsize=1)
        except OSError as e:
            raise HoahError(f"could not start HOAH server {self.cmd}: {e}") from e
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        try:
            init = self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                            "clientInfo": CLIENT_INFO})
            self.server_info = init.get("serverInfo", {})
            self._notify("notifications/initialized")
            tools = self._rpc("tools/list", {}).get("tools") or []
            if not any(t.get("name") == TOOL_NAME for t in tools):
                raise HoahError(f"server {self.cmd} offers no tool named {TOOL_NAME}")
        except Exception:
            self.close()
            raise

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, msg: Dict[str, Any]) -> None:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise HoahError(f"HOAH server closed its input: {e}") from e

    def _notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def _rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self._n += 1
        mid = self._n
        self._send({"jsonrpc": "2.0", "id": mid, "method": method, "params": params})
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty as e:
                raise HoahError(f"HOAH {method}: no reply in {self.timeout:g}s") from e
            if line is None:
                raise HoahError(f"HOAH server exited during {method}")
            try:
                msg = json.loads(line)
            except ValueError:
                continue                       # not ours (stray stdout line)
            if msg.get("id") != mid:
                continue                       # a notification or a server request: ignore
            if "error" in msg:
                raise HoahError(f"HOAH {method}: {msg['error'].get('message')}")
            return msg.get("result") or {}

    def call(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.call_tool(TOOL_NAME, args)

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return tool_payload(self._rpc("tools/call", {"name": name, "arguments": args}))

    def close(self) -> None:
        p = getattr(self, "proc", None)
        if p and p.poll() is None:
            try:
                p.stdin.close()
                p.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()


def make_client(cmd: str = "", timeout: float = 30.0):
    """cmd empty: this repo's server in process; otherwise start `cmd` over stdio."""
    return StdioHoahClient(cmd, timeout=timeout) if cmd else InProcessHoahClient()
