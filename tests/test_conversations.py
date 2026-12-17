"""Rounds grouped into conversations: within one the planner keeps its earlier rounds in full; a fresh one starts
from the memory and the round summaries (worldrua.planner.agent, worldrua.planner.codex)."""

import sys
import threading
import time

import pytest

from worldrua.base.io_utils import read_json
from worldrua.planner.agent import CONTINUES, RESTARTS, Agent
from worldrua.planner.codex import CodexPlanner, RoundUsage, usage_since
from tests.conftest import publish, synthetic_observation
from tests.test_codex_rounds import FakeCodex, wait_group


def make_agent(root, rounds):
    a = Agent(root, {"model": "fake", "reasoning_effort": "low", "sandbox_python": sys.executable, "sandbox_memory_mib": 2048,
                     "max_turn_retries": 1, "checkpoint_reviewer": "judge", "judge_url": None, "conversation_rounds": rounds})
    a.sandbox.execute("print('SANDBOX_READY')", root / "planner" / "preflight", time.time() + 60)
    a.mcp.start()
    return a


@pytest.fixture
def agent3(episode_root):
    a = make_agent(episode_root, 3)
    yield a
    a.mcp.stop()
    a.sandbox.close()


def play(agent, root, count, first=0):
    for index in range(first, first + count):
        agent.codex.script.append([("submit_trajectory", wait_group(f"memory after round {index + 1}"))])
        agent.respond(publish(root, synthetic_observation(f"obs_{index:05d}"), round_no=index + 1))


def test_a_conversation_is_continued_for_its_rounds_and_then_restarts(agent3, episode_root):
    agent3.codex = FakeCodex(agent3.mcp.url, [])
    play(agent3, episode_root, 5)
    assert [seen["thread"] for seen in agent3.codex.seen] == ["new", "continue", "continue", "new", "continue"]
    contexts = [(episode_root / "rounds" / f"{n:03d}" / "context.md").read_text() for n in range(1, 6)]
    for text in (contexts[0], contexts[3]):  # a conversation's first round carries everything
        assert "## Official task description" in text and "## Your memory" in text and "## Earlier rounds" in text
    assert RESTARTS not in contexts[0] and RESTARTS in contexts[3] and "memory after round 3" in contexts[3]
    for text in (contexts[1], contexts[2], contexts[4]):  # a continued round only adds the new observation
        assert CONTINUES in text and "## Current observation" in text
        assert "## Task brief" not in text and "## Earlier rounds" not in text and "## Your memory" not in text
    records = [read_json(episode_root / "rounds" / f"{n:03d}" / "round.json")["conversation"] for n in range(1, 6)]
    assert [(r["index"], r["round"], r["continued"]) for r in records] == [(1, 1, False), (1, 2, True), (1, 3, True),
                                                                           (2, 1, False), (2, 2, True)]


def test_a_full_context_or_a_failed_round_ends_the_conversation(agent3, episode_root):
    agent3.codex = FakeCodex(agent3.mcp.url, [])
    play(agent3, episode_root, 1)
    agent3.codex.context_tokens = 200000  # more than 0.6 of the 258,400-token window
    play(agent3, episode_root, 1, first=1)
    agent3.codex.context_tokens = 20000
    play(agent3, episode_root, 1, first=2)
    agent3.codex.status = "failed"
    play(agent3, episode_root, 1, first=3)
    agent3.codex.status = "completed"
    play(agent3, episode_root, 1, first=4)
    assert [seen["thread"] for seen in agent3.codex.seen] == ["new", "continue", "new", "continue", "new"]


def test_one_round_per_conversation_is_the_old_behaviour(episode_root):
    agent = make_agent(episode_root, 1)
    try:
        agent.codex = FakeCodex(agent.mcp.url, [])
        play(agent, episode_root, 2)
        assert [seen["thread"] for seen in agent.codex.seen] == ["ephemeral", "ephemeral"]
        text = (episode_root / "rounds" / "002" / "context.md").read_text()
        assert "## Official task description" in text and RESTARTS not in text and CONTINUES not in text
        assert read_json(episode_root / "rounds" / "002" / "round.json")["conversation"] is None
    finally:
        agent.mcp.stop()
        agent.sandbox.close()


def test_usage_since():
    assert usage_since(RoundUsage(80, 50, 9, 3), RoundUsage(30, 10, 4, 1)).as_dict() == {"input": 50, "cached": 40,
                                                                                       "output": 5, "reasoning": 2}
    assert usage_since(RoundUsage(10, 0, 0, 0), RoundUsage(30, 10, 4, 1)).as_dict() == {"input": 0, "cached": 0,
                                                                                      "output": 0, "reasoning": 0}


class FakeTurn:
    def __init__(self, events):
        self.events = events

    def stream(self):
        yield from self.events

    def interrupt(self):
        pass


class FakeThread:
    def __init__(self, sdk):
        self.sdk, self.total = sdk, 0

    def turn(self, inputs, effort=None):
        self.total += self.sdk.per_turn
        self.sdk.turns.append((self, len(inputs)))
        usage = {"last": {"input_tokens": 14000 + self.total // 10}, "model_context_window": 258400,
                 "total": {"input_tokens": self.total, "cached_input_tokens": self.total // 2, "output_tokens": self.total // 100,
                           "reasoning_output_tokens": 0}}
        return FakeTurn([{"method": "thread/tokenUsage/updated", "payload": {"token_usage": usage}},
                         {"method": "turn/completed", "payload": {"turn": {"status": self.sdk.status}}}])


class FakeSdk:
    def __init__(self):
        self.threads, self.turns, self.per_turn, self.status = [], [], 30000, "completed"

    def thread_start(self, **kwargs):
        self.threads.append(FakeThread(self))
        return self.threads[-1]


def run(planner, thread):
    done = threading.Event()
    done.set()
    return planner.run_round(instructions="prompt", parts=["context"], deadline=time.time() + 30, done=done, thread=thread)


def test_the_provider_keeps_one_thread_and_reports_each_rounds_own_usage(tmp_path):
    pytest.importorskip("openai_codex")
    planner = CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path)
    planner.codex = sdk = FakeSdk()
    first, second = run(planner, "new"), run(planner, "continue")
    assert len(sdk.threads) == 1 and planner.conversations == 1
    assert (first.thread, first.usage.input) == ("new", 30000) and (second.thread, second.usage.input) == ("continue", 30000)
    assert second.usage.cached == 15000 and second.context_tokens == 20000 and second.context_window == 258400
    review = run(planner, "ephemeral")  # the checkpoint's own thread leaves the conversation alone
    assert len(sdk.threads) == 2 and review.usage.input == 30000 and review.thread == "ephemeral"
    third = run(planner, "continue")
    assert sdk.turns[-1][0] is sdk.threads[0] and third.usage.input == 30000
    sdk.status = "failed"
    assert run(planner, "continue").status == "failed"
    sdk.status = "completed"
    fresh = run(planner, "continue")  # nothing is added to a conversation that ended in a failure
    assert len(sdk.threads) == 3 and fresh.thread == "new" and fresh.usage.input == 30000 and planner.conversations == 2


BUSY = {"message": "exceeded retry limit, last status: 429 Too Many Requests",
        "codex_error_info": {"response_too_many_failed_attempts": {"http_status_code": 429}}}


class BusyThread(FakeThread):
    """A thread whose first ``sdk.busy`` turns are refused by the model service."""

    def turn(self, inputs, effort=None):
        if self.sdk.busy > 0:
            self.sdk.busy -= 1
            self.sdk.turns.append((self, len(inputs)))
            return FakeTurn([{"method": "error", "payload": {"error": BUSY, "will_retry": False}},
                             {"method": "turn/completed", "payload": {"turn": {"status": "failed", "error": BUSY}}}])
        return super().turn(inputs, effort)


class BusySdk(FakeSdk):
    def __init__(self, busy):
        super().__init__()
        self.busy = busy

    def thread_start(self, **kwargs):
        self.threads.append(BusyThread(self))
        return self.threads[-1]


def test_a_busy_model_service_is_recognised_by_its_error():
    from worldrua.planner.codex import provider_busy

    assert provider_busy(BUSY["message"]) and provider_busy('{"http_status_code": 503}') and provider_busy("server overloaded")
    assert not provider_busy(None) and not provider_busy("") and not provider_busy("You have hit your usage limit.")
    assert not provider_busy("tool call failed: 4290 points do not fit")


def test_a_busy_model_service_is_waited_out_and_asked_again(tmp_path, monkeypatch):
    pytest.importorskip("openai_codex")
    from worldrua.planner import codex as provider

    monkeypatch.setattr(provider, "PROVIDER_WAITS_S", (0.01,))
    planner = CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path)
    planner.codex = sdk = BusySdk(busy=2)
    done = threading.Event()  # open: the round has no final tool call yet
    result = planner.run_round(instructions="prompt", parts=["context"], deadline=time.time() + 300, done=done,
                               followups=[["nudge"]], thread="new")
    # Two refused turns, each asked again after a wait; then the turn that went through, then the planned follow-up.
    assert len(sdk.turns) == 4 and len(sdk.threads) == 1
    assert result.status == "completed" and result.error is None
    assert result.provider_waits == 2
    assert planner._conversation is sdk.threads[0]  # the conversation is kept: nothing failed in the end


def test_a_service_that_stays_busy_ends_the_round_as_before(tmp_path, monkeypatch):
    pytest.importorskip("openai_codex")
    from worldrua.planner import codex as provider

    monkeypatch.setattr(provider, "PROVIDER_WAITS_S", (0.01,))
    monkeypatch.setattr(provider, "PROVIDER_WAIT_TOTAL_S", 0.03)
    planner = CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path)
    planner.codex = sdk = BusySdk(busy=50)
    result = planner.run_round(instructions="prompt", parts=["context"], deadline=time.time() + 300,
                               done=threading.Event(), followups=[["nudge"]], thread="new")
    assert result.status == "failed" and "429" in result.error and result.provider_waits == 3 and len(sdk.turns) == 4
    assert planner._conversation is None  # a conversation that ended in a failure is not continued


def test_a_round_that_has_no_time_left_does_not_wait(tmp_path):
    pytest.importorskip("openai_codex")
    planner = CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path)
    planner.codex = sdk = BusySdk(busy=50)
    result = planner.run_round(instructions="prompt", parts=["context"], deadline=time.time() + 20,
                               done=threading.Event(), thread="ephemeral")
    assert result.status == "failed" and result.provider_waits == 0 and len(sdk.turns) == 1
