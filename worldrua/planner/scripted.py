"""A scripted stand-in for the codex provider: it plays a fixed list of tool calls against the planner's MCP
server, so that the whole chain (planner process, Python workspace, episode, executor, simulator) can be checked
without any model call.

The script is a JSON list of rounds; a round is a list of ``[tool_name, arguments]`` pairs, played in order::

    [[["run_python", {"code": "print(obs.state()['control_steps_used'])"}],
      ["submit_trajectory", {"memory": "...", "groups": [...]}]],
     ...]

When the script is used up the provider reports a failed turn, which ends the planning (the episode then holds
until the evaluator closes it). Select it with ``codex_script`` in the planner configuration
(WORLDRUA_CODEX_SCRIPT for the policy shell).
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from .codex import RoundUsage, TurnResult


def mcp_call(url: str, name: str, arguments: dict, timeout_s: float = 900.0) -> dict:
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    request = urllib.request.Request(url, data=json.dumps(message).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout_s) as response:
        return json.loads(response.read())["result"]


class ScriptedCodex:
    def __init__(self, mcp_url: str, script: list):
        self.url, self.script, self.played = mcp_url, [list(r) for r in script], 0

    @classmethod
    def from_file(cls, mcp_url: str, path) -> "ScriptedCodex":
        return cls(mcp_url, json.loads(Path(path).read_text()))

    def run_round(self, *, instructions, parts, deadline, done, log_path=None, followups=None, effort=None,
                  done_grace_s=10.0, should_stop=None, thread="ephemeral") -> TurnResult:
        started = time.monotonic()
        if not self.script:
            return TurnResult(status="failed", error="scripted provider: the script is finished", thread=thread)
        calls, results = self.script.pop(0), []
        self.played += 1
        for name, arguments in calls:
            result = mcp_call(self.url, name, arguments)
            results.append({"tool": name, "is_error": bool(result.get("isError")),
                            "text": "\n".join(b.get("text", "") for b in result.get("content", []) if b.get("type") == "text")})
        if log_path:
            with open(log_path, "a") as handle:
                for item in results:
                    handle.write(json.dumps({"t": round(time.time(), 3), "method": "scripted/toolResult", "payload": item}) + "\n")
        return TurnResult(status="completed", usage=RoundUsage(), final_message="scripted round", tool_calls=len(results),
                          seconds=round(time.monotonic() - started, 1), thread=thread)

    def ask(self, **_kwargs) -> TurnResult:
        return TurnResult(status="completed", final_message='{"decision": "CONTINUE", "reason": "scripted reviewer"}')

    def close(self):
        pass
