"""The provider's round handling: one round = one codex turn whose tools are served over MCP (no codex here).

A fake codex plays the turn: it calls the planner's MCP tools over HTTP as the codex child would, then reports
token usage. The agent must stage the observation, build the round context, run Python in the workspace, accept
or refuse a submission, write the episode's reply, and record the round.
"""

import json
import sys
import time
import urllib.request

import pytest

from worldrua.base.io_utils import read_json
from worldrua.planner.agent import Agent
from worldrua.planner.codex import RoundUsage, TurnResult
from tests.conftest import publish, synthetic_observation


def mcp_call(url, name, arguments):
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    request = urllib.request.Request(url, data=json.dumps(message).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=60) as response:
        return json.loads(response.read())["result"]


class FakeCodex:
    def __init__(self, url, script):
        self.url, self.script, self.seen = url, script, []
        self.status, self.context_tokens = "completed", 20000

    def run_round(self, *, instructions, parts, deadline, done, log_path=None, followups=None, effort=None, done_grace_s=10.0,
                  should_stop=None, thread="ephemeral"):
        self.seen.append({"instructions": instructions, "parts": parts, "followups": followups, "thread": thread})
        results = [mcp_call(self.url, name, args) for name, args in self.script.pop(0)]
        self.seen[-1]["results"] = results
        return TurnResult(status=self.status, usage=RoundUsage(1000, 400, 50, 20), final_message="done", tool_calls=len(results),
                          context_tokens=self.context_tokens, context_window=258400, thread=thread)

    def ask(self, **kwargs):
        raise AssertionError("no codex checkpoint in this test")

    def close(self):
        pass


def wait_group(memory="plan: wait"):
    return {"memory": memory, "groups": [{"active_arms": "none", "grippers": {"left": {"command": "keep", "when": "before"},
                                                                             "right": {"command": "keep", "when": "before"}},
                                          "duration_s": 0.5}]}


@pytest.fixture
def agent(episode_root):
    a = Agent(episode_root, {"model": "fake", "reasoning_effort": "low", "sandbox_python": sys.executable,
                             "sandbox_memory_mib": 2048, "max_turn_retries": 1, "checkpoint_reviewer": "judge", "judge_url": None})
    a.sandbox.execute("print('SANDBOX_READY')", episode_root / "planner" / "preflight", time.time() + 60)
    a.mcp.start()
    yield a
    a.mcp.stop()
    a.sandbox.close()


def test_a_round_runs_python_submits_once_and_is_recorded(agent, episode_root):
    req = publish(episode_root, synthetic_observation("obs_00000"))
    code = "t = geom.target_from_state(obs.state()['state']['left'])\nprint(len(t['target_points']), 'skills' in globals())"
    bad = {"groups": [{"active_arms": "left", "left": {"target_points": [[0, 0, 0.9], [0, 0, 0.9]], "orientation_point": [0, 0, 1]},
                       "grippers": {"left": {"command": "keep", "when": "before"}, "right": {"command": "keep", "when": "before"}},
                       "duration_s": 0}]}
    agent.codex = FakeCodex(agent.mcp.url, [[("run_python", {"code": code}), ("submit_trajectory", bad),
                                             ("submit_trajectory", wait_group()), ("run_python", {"code": "print(1)"})]])
    assert agent.respond(req) is None  # the accepted tool wrote the reply itself
    results = agent.codex.seen[0]["results"]
    assert not results[0]["isError"] and "2 False" in results[0]["content"][0]["text"]
    assert results[1]["isError"] and "5–85 mm" in results[1]["content"][0]["text"]
    assert not results[2]["isError"] and results[3]["isError"]  # the round closed after the accepted submission
    reply = read_json(episode_root / "observations" / "obs_00000" / "reply.json")
    assert reply["request_id"] == req["request_id"] and reply["payload"]["groups"][0]["active_arms"] == "none"
    record = read_json(episode_root / "rounds" / "001" / "round.json")
    assert record["status"] == "submitted" and record["memory"] == "plan: wait"
    assert record["grippers"]["left"]["possession"] == "empty" and record["grippers"]["right"]["measured_gap_mm"] == 88.8
    assert record["tokens"] == {"input": 1000, "cached": 400, "output": 50, "reasoning": 20}
    assert len(record["python_calls"]) == 1 and (episode_root / "rounds" / "001" / "python" / "01" / "code.py").is_file()
    assert record["rejected_calls"][0]["tool"] == "submit_trajectory"
    usage = read_json(episode_root / "planner" / "usage.json")
    assert usage["total"]["input"] == 1000 and usage["rounds"]["1"]["output"] == 50
    context = (episode_root / "rounds" / "001" / "context.md").read_text()
    assert "## Official task description\n## Description\n\nNest the three bowls into one stack" in context
    assert "Stack the three bowls together." in context and "Task rules" not in context and "Task brief" not in context
    parts = agent.codex.seen[0]["parts"]
    assert sum(isinstance(p, dict) and "image" in p for p in parts) == 3


def test_the_next_round_sees_memory_the_first_round_and_its_execution(agent, episode_root):
    first = publish(episode_root, synthetic_observation("obs_00000"))
    agent.codex = FakeCodex(agent.mcp.url, [[("submit_trajectory", wait_group("plan A; step 1 sent"))],
                                            [("submit_trajectory", wait_group("plan A; step 2"))]])
    agent.respond(first)
    second_obs = synthetic_observation("obs_00001")
    second_obs["last_execution"] = {"status": "complete", "executed_steps": 13, "arrival": {}, "gripper_events": []}
    second = publish(episode_root, second_obs, round_no=2)
    agent.respond(second)
    context = (episode_root / "rounds" / "002" / "context.md").read_text()
    assert "plan A; step 1 sent" in context
    summary = json.loads(context.split("## Earlier rounds\n", 1)[1].split("\n", 1)[0])
    assert summary[0]["round"] == 1 and summary[0]["execution"]["feedback"]["executed_steps"] == 13


def test_a_turn_without_a_final_tool_replans(agent, episode_root):
    req = publish(episode_root, synthetic_observation("obs_00000"))
    agent.codex = FakeCodex(agent.mcp.url, [[("run_python", {"code": "print('thinking')"})]])
    assert agent.respond(req) == {"tool": "harness_replan", "reason": "no_submission"}
    assert agent.codex.seen[0]["followups"]  # the nudge turn was offered
    assert read_json(episode_root / "rounds" / "001" / "round.json")["status"] == "no_submission"


def test_a_superseded_or_expired_request_gets_no_reply(agent, episode_root):
    req = publish(episode_root, synthetic_observation("obs_00000"), deadline_s=30)
    agent.codex = FakeCodex(agent.mcp.url, [[("submit_trajectory", wait_group())], [("submit_trajectory", wait_group())]])
    (episode_root / "READY.json").write_text(json.dumps(dict(req, request_id="newer")))
    agent.respond(req)
    assert not (episode_root / "observations" / "obs_00000" / "reply.json").exists()
    assert "planning window ended" in agent.codex.seen[0]["results"][0]["content"][0]["text"]
    (episode_root / "READY.json").write_text(json.dumps(req))
    with pytest.raises(TimeoutError):  # run() books this as a planning error; no reply either way
        agent.respond(dict(req, deadline=time.time() + 0.3))
    assert not (episode_root / "observations" / "obs_00000" / "reply.json").exists()


def test_end_attempt_needs_evidence_of_recovery(agent, episode_root):
    req = publish(episode_root, synthetic_observation("obs_00000"))
    weak = {"outcome": "abandoned", "basis": "irrecoverable_state", "reason": "hard", "recovery_attempts": []}
    good = dict(weak, recovery_attempts=["tried both arms"], reason="the bowl fell off the table")
    agent.codex = FakeCodex(agent.mcp.url, [[("end_attempt", weak), ("end_attempt", good)]])
    agent.respond(req)
    results = agent.codex.seen[0]["results"]
    assert results[0]["isError"] and not results[1]["isError"]
    assert read_json(episode_root / "observations" / "obs_00000" / "reply.json")["payload"]["tool"] == "end_attempt"


def test_rounds_without_any_tool_call_stop_the_episode_early(agent, episode_root):
    agent.codex = FakeCodex(agent.mcp.url, [[], []])
    first = publish(episode_root, synthetic_observation("obs_00000"))
    assert agent.respond(first) == {"tool": "harness_replan", "reason": "no_submission"}
    second = publish(episode_root, synthetic_observation("obs_00001"), round_no=2)
    assert agent.respond(second) == {"tool": "harness_stop", "reason": "planner_tools_unavailable"}


def test_the_token_budget_stops_planning(agent, episode_root):
    agent.config["max_input_tokens"] = 1500
    agent.codex = FakeCodex(agent.mcp.url, [[("submit_trajectory", wait_group())]])
    agent.respond(publish(episode_root, synthetic_observation("obs_00000")))  # 1000 input tokens used
    agent.codex.script.append([("submit_trajectory", wait_group())])
    agent.respond(publish(episode_root, synthetic_observation("obs_00001"), round_no=2))  # 2000 >= 1500 now
    third = publish(episode_root, synthetic_observation("obs_00002"), round_no=3)
    assert agent.respond(third) == {"tool": "harness_stop", "reason": "planner_token_budget"}
