"""Model Context Protocol (MCP) JSON-RPC 2.0 stdio Client & ToolRegistry Bridge.

Implements the standard MCP stdio transport lifecycle directly in pure Python:
1. Spawn external MCP server subprocess via stdin/stdout pipes.
2. Perform JSON-RPC 2.0 `initialize` handshake & send `notifications/initialized`.
3. Call `tools/list` to dynamically discover remote tools and their JSON Schemas.
4. Register each discovered tool into `ToolRegistry` and forward invocations to `tools/call`.

Compatible with both the included `mcp_servers/git_inspector_server.py` and standard
external stdio MCP servers (e.g. FastMCP / @modelcontextprotocol/server-*).
"""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_agent.sandbox import PermissionLevel
from mini_agent.tools import ToolRegistry, ToolSpec


@dataclass
class MCPToolDescriptor:
    name: str
    description: str
    input_schema: dict[str, Any]


class MCPStdioClient:
    """Thread-safe JSON-RPC 2.0 stdio client speaking the Model Context Protocol."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        server_name: str,
        command: list[str],
        cwd: Path | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.server_name = server_name
        self.command = command
        self.cwd = str(cwd) if cwd else None
        self.timeout_sec = timeout_sec
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._lock = threading.Lock()
        self.server_info: dict[str, Any] = {}

    def start(self) -> dict[str, Any]:
        """Launch the MCP server process and complete the initialize handshake."""
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        init_result = self._request(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "mini-code-agent", "version": "0.1.0"},
            },
        )
        self.server_info = init_result.get("serverInfo", {})
        self._notify("notifications/initialized", {})
        return init_result

    def close(self) -> None:
        """Gracefully shut down the MCP server subprocess and close all stdio pipes."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
            proc.wait(timeout=2)
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream and not stream.closed:
                    stream.close()

    def __enter__(self) -> MCPStdioClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP server is not running.")
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        with self._lock:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MCP server is not running.")
        with self._lock:
            self._req_id += 1
            req_id = self._req_id
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            while True:
                raw_line = self._proc.stdout.readline()
                if not raw_line:
                    stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                    raise RuntimeError(f"MCP server '{self.server_name}' closed stdout unexpectedly: {stderr_out}")
                line = raw_line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                # Skip server-initiated notifications while awaiting matching response id
                if msg.get("id") != req_id:
                    continue
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"MCP error ({method}): {msg['error']}")
                return msg.get("result", {})

    def list_tools(self) -> list[MCPToolDescriptor]:
        result = self._request("tools/list", {})
        tools: list[MCPToolDescriptor] = []
        for item in result.get("tools", []):
            tools.append(
                MCPToolDescriptor(
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    input_schema=dict(item.get("inputSchema", {"type": "object", "properties": {}})),
                )
            )
        return tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        result = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        blocks = result.get("content", [])
        texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict)]
        output = "\n".join(t for t in texts if t).strip()
        if result.get("isError"):
            return f"MCP Tool Error ({tool_name}): {output}"
        return output or json.dumps(result, ensure_ascii=False)

    def register_into(
        self,
        registry: ToolRegistry,
        permission: PermissionLevel = PermissionLevel.READ_ONLY,
    ) -> list[str]:
        """Discover all tools from this MCP server and mount them into ToolRegistry."""
        registered: list[str] = []
        for desc in self.list_tools():
            prefixed_name = f"mcp_{self.server_name}_{desc.name}"

            def _make_handler(remote_name: str):
                def _handler(**kwargs: Any) -> str:
                    return self.call_tool(remote_name, kwargs)

                return _handler

            registry.register(
                ToolSpec(
                    name=prefixed_name,
                    description=f"[MCP:{self.server_name}] {desc.description}",
                    parameters=desc.input_schema,
                    handler=_make_handler(desc.name),
                    permission=permission,
                    source="mcp",
                )
            )
            registered.append(prefixed_name)
        return registered
