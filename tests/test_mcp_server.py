"""The stdlib MCP server the codex child reaches (worldrua.planner.mcp_server)."""

import json
import urllib.request

import pytest

from worldrua.planner.mcp_server import McpServer, Tool, text_block


def post(url, message):
    request = urllib.request.Request(url, data=json.dumps(message).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        body = response.read()
        return response.status, (json.loads(body) if body else None)


@pytest.fixture
def server():
    calls = []

    def echo(args):
        calls.append(args)
        if args.get("fail"):
            raise RuntimeError("boom")
        return [text_block("got " + json.dumps(args))], False

    srv = McpServer([Tool("echo", "Echo.", {"type": "object", "properties": {"x": {"type": "integer"}}}, echo)])
    srv.start()
    yield srv, calls
    srv.stop()


def test_initialize_list_and_call(server):
    srv, calls = server
    status, reply = post(srv.url, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                   "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}}})
    assert status == 200 and reply["result"]["protocolVersion"] == "2025-03-26"
    assert post(srv.url, {"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202
    status, reply = post(srv.url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert [t["name"] for t in reply["result"]["tools"]] == ["echo"]
    status, reply = post(srv.url, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "arguments": {"x": 1}}})
    assert reply["result"] == {"content": [{"type": "text", "text": 'got {"x": 1}'}], "isError": False}
    assert calls == [{"x": 1}]


def test_tool_errors_and_unknown_tools_are_results_not_crashes(server):
    srv, _ = server
    _, reply = post(srv.url, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "echo", "arguments": {"fail": True}}})
    assert reply["result"]["isError"] and "boom" in reply["result"]["content"][0]["text"]
    _, reply = post(srv.url, {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope", "arguments": {}}})
    assert reply["result"]["isError"]
    _, reply = post(srv.url, {"jsonrpc": "2.0", "id": 6, "method": "resources/list"})
    assert reply["error"]["code"] == -32601
