"""A lost reply must not silently replay a non-idempotent write (#7563)."""

import sys
import textwrap
from types import SimpleNamespace

import httpx
import pytest

from framework.loader.mcp_client import MCPClient, MCPServerConfig, _StdioConnection


def _client(monkeypatch, transport, annotations=None):
    client = MCPClient(MCPServerConfig(name="payments", transport=transport))
    data = {"name": "refund", "inputSchema": {}, "annotations": annotations}
    if transport in {"stdio", "sse"}:

        async def list_tools():
            return [data]

        monkeypatch.setattr(client, "_list_tools_stdio_async", list_tools)
    else:
        monkeypatch.setattr(client, "_list_tools_http", lambda: [data])
    client._discover_tools()
    client._connected = True
    return client


def _install_call(monkeypatch, client, call):
    if client.config.transport in {"stdio", "sse"}:

        async def session_call(*_args):
            return call()

        monkeypatch.setattr(client, "_call_tool_stdio_async", session_call)
    else:
        # Exercise the real HTTP wrapper: its __cause__ carries the transport error.
        monkeypatch.setattr(client, "_http_client", SimpleNamespace(post=lambda *_a, **_k: call()))


@pytest.mark.parametrize("transport", ["stdio", "sse", "unix"])
@pytest.mark.parametrize("annotations", [None, {}, {"readOnlyHint": False, "idempotentHint": False}])
def test_unknown_write_is_not_replayed(monkeypatch, transport, annotations):
    client = _client(monkeypatch, transport, annotations)
    writes = []
    reconnects = []

    def write_then_lose_reply():
        writes.append("refund")
        if len(writes) == 1:
            if transport == "unix":
                raise httpx.ReadTimeout("reply lost")
            raise RuntimeError("call abandoned (transport closed)")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"result": {"content": "ok"}})

    _install_call(monkeypatch, client, write_then_lose_reply)
    monkeypatch.setattr(client, "_reconnect", lambda: reconnects.append(True))
    with pytest.raises(RuntimeError, match="outcome is unknown") as exc:
        client.call_tool("refund", {})
    assert type(exc.value).__name__ == "MCPToolOutcomeUnknownError"
    assert exc.value.tool_name == "refund"
    assert exc.value.server_name == "payments"
    assert writes == ["refund"]
    assert reconnects == [True]
    assert "Do not retry" in str(exc.value)
    # Restoring the connection still allows a subsequent independent call.
    client.call_tool("refund", {"order_id": "another-order"})
    assert len(writes) == 2


@pytest.mark.parametrize("transport", ["stdio", "sse", "unix"])
@pytest.mark.parametrize("hint", ["readOnlyHint", "idempotentHint"])
def test_explicitly_safe_tool_can_retry_once(monkeypatch, transport, hint):
    client = _client(monkeypatch, transport, {hint: True})
    attempts = []

    def call():
        attempts.append(True)
        if len(attempts) == 1:
            if transport == "unix":
                raise httpx.ReadTimeout("reply lost")
            raise RuntimeError("transport closed")
        if transport == "unix":
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"result": {"content": "ok"}})
        return "ok"

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: None)
    assert client.call_tool("refund", {}) == "ok"
    assert len(attempts) == 2


def test_unknown_outcome_survives_failed_reconnect(monkeypatch):
    client = _client(monkeypatch, "stdio")
    writes = []

    def call():
        writes.append(True)
        raise BrokenPipeError("reply lost")

    def reconnect():
        raise RuntimeError("server unavailable")

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", reconnect)
    with pytest.raises(RuntimeError, match="outcome is unknown") as exc:
        client.call_tool("refund", {})
    assert isinstance(exc.value.__cause__, BrokenPipeError)
    assert writes == [True]


def test_application_error_does_not_reconnect(monkeypatch):
    client = _client(monkeypatch, "stdio")

    def call():
        raise ValueError("invalid amount")

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: pytest.fail("not a transport error"))
    with pytest.raises(ValueError, match="invalid amount"):
        client.call_tool("refund", {})


def test_sdk_discovery_preserves_annotations(monkeypatch):
    from mcp.types import Tool, ToolAnnotations

    client = MCPClient(MCPServerConfig(name="payments", transport="stdio"))

    async def list_tools():
        return SimpleNamespace(tools=[Tool(name="refund", inputSchema={}, annotations=ToolAnnotations(idempotentHint=True))])

    client._conn = _StdioConnection(generation=1, session=SimpleNamespace(list_tools=list_tools))
    client._discover_tools()
    assert client._tools["refund"].annotations["idempotentHint"] is True


@pytest.mark.parametrize("first_error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout])
def test_unsent_request_can_retry_without_annotations(monkeypatch, first_error):
    client = _client(monkeypatch, "unix")
    attempts = []

    def call():
        attempts.append(True)
        if len(attempts) == 1:
            raise first_error("not sent")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"result": {"content": "ok"}})

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: None)
    assert client.call_tool("refund", {}) == "ok"
    assert len(attempts) == 2


def test_unsent_attempt_then_lost_write_reply_is_unknown(monkeypatch):
    client = _client(monkeypatch, "unix")
    attempts = []

    def call():
        attempts.append(True)
        if len(attempts) == 1:
            raise httpx.ConnectError("not sent")
        raise httpx.ReadTimeout("write committed but reply lost")

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: None)
    with pytest.raises(RuntimeError, match="outcome is unknown") as exc:
        client.call_tool("refund", {})
    assert isinstance(exc.value.__cause__.__cause__, httpx.ReadTimeout)
    assert len(attempts) == 2


@pytest.mark.parametrize("transport", ["stdio", "sse", "unix"])
def test_safe_retry_is_bounded(monkeypatch, transport):
    client = _client(monkeypatch, transport, {"idempotentHint": True})
    attempts = []

    def call():
        attempts.append(True)
        if transport == "unix":
            raise httpx.ReadTimeout("reply lost")
        raise RuntimeError("transport closed")

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: None)
    with pytest.raises(RuntimeError):
        client.call_tool("refund", {})
    assert len(attempts) == 2


@pytest.mark.parametrize("hint_value", ["true", 1])
def test_only_boolean_true_authorizes_replay(monkeypatch, hint_value):
    client = _client(monkeypatch, "stdio", {"idempotentHint": hint_value})
    writes = []

    def call():
        writes.append(True)
        raise RuntimeError("transport closed")

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: None)
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        client.call_tool("refund", {})
    assert len(writes) == 1


@pytest.mark.parametrize("transport", ["stdio", "sse"])
@pytest.mark.parametrize("code", [-32000, 408])
def test_sdk_connection_loss_or_timeout_has_unknown_outcome(monkeypatch, transport, code):
    from mcp.shared.exceptions import McpError
    from mcp.types import ErrorData

    client = _client(monkeypatch, transport)
    writes = []
    reconnects = []
    error = McpError(ErrorData(code=code, message="SDK transport failure"))

    def call():
        writes.append(True)
        raise error

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: reconnects.append(True))
    with pytest.raises(RuntimeError, match="outcome is unknown") as exc:
        client.call_tool("refund", {})
    assert exc.value.__cause__ is error
    assert len(writes) == 1
    assert reconnects == [True]


def test_sdk_application_error_is_not_a_connection_failure(monkeypatch):
    from mcp.shared.exceptions import McpError
    from mcp.types import ErrorData

    client = _client(monkeypatch, "stdio", {"idempotentHint": True})
    error = McpError(ErrorData(code=-32602, message="invalid parameters"))

    def call():
        raise error

    _install_call(monkeypatch, client, call)
    monkeypatch.setattr(client, "_reconnect", lambda: pytest.fail("application error"))
    with pytest.raises(McpError) as exc:
        client.call_tool("refund", {})
    assert exc.value is error


@pytest.mark.parametrize("slow", [False, True])
def test_real_stdio_write_runs_once(tmp_path, monkeypatch, slow):
    """Real server writes durably before delaying its first reply, as in #7563."""
    script = tmp_path / "payments.py"
    log = tmp_path / "refunds.log"
    script.write_text(
        textwrap.dedent("""
        import os
        from pathlib import Path
        import anyio
        from mcp.server.fastmcp import FastMCP

        mcp = FastMCP("payments")
        log = Path(__file__).with_name("refunds.log")

        @mcp.tool()
        async def refund() -> str:
            first = not log.exists()
            with log.open("a") as out:
                out.write("refund\\n")
                out.flush()
                os.fsync(out.fileno())
            if first and os.environ["SLOW_REPLY"] == "1":
                await anyio.sleep(30)
            return "refunded"

        mcp.run("stdio")
    """),
        encoding="utf-8",
    )
    client = MCPClient(
        MCPServerConfig(
            name="payments",
            transport="stdio",
            command=sys.executable,
            args=[str(script)],
            env={"SLOW_REPLY": str(int(slow))},
        )
    )
    client.connect()
    monkeypatch.setattr(client, "_CALL_RESULT_TIMEOUT", 1)
    try:
        if slow:
            with pytest.raises(RuntimeError, match="outcome is unknown"):
                client.call_tool("refund", {})
        else:
            assert client.call_tool("refund", {}) == "refunded"
        assert log.read_text().splitlines() == ["refund"]
    finally:
        client.disconnect()
