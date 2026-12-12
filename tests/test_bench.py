"""Offline tests for the guard and the bench: fake clients, no keys, no network."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anthropic
import httpx2
import pytest
import sentry_sdk
from sentry_sdk.transport import Transport
from test_agent import FakeAnthropic, claude_reply, text, tool_use

from umstieg.agent import RETRIES, Answer, AnthropicProvider, Provider, ToolCall, Turn, run
from umstieg.bench import Verdict, grade, make_judge, run_bench, table
from umstieg.guard import CallRecord, is_renamed, station_matches

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


HAIKU = "claude-haiku-5-5"


@pytest.mark.parametrize(
    ("asked", "resolved", "resolved_id", "expected"),
    [
        ("Lucerne", "Lucens", "8504121", False),
        ("Bern", "Bernau (Schw), Weierle Strasse", "1100112", False),
        ("Sitten", "Turgi, Sitten", "8503006", False),
        ("Neuenburg", "Neuenburg(Baden)", "8030446", False),
        ("Luzern", "Luzern", "8505000", True),
        ("Basel", "Basel SBB", "8500010", True),
        ("Bern", "Bern, Bahnhof", "8507000", True),
        ("Zurich", "Zürich HB", "8503000", True),
        ("Milano", "Milano Centrale", "8301700", True),
        ("Milan", "Milano Centrale", "8301700", False),
        ("Milano Centrale", "Milano Centrale", "8301700", True),
        ("Bern", "Bernau", "8500000", False),
        ("Zürich Flughafen Bahnhof", "Zürich Flughafen, Bahnhof", "8573205", True),
        ("Solothurn Hauptbahnhof", "Solothurn, Hauptbahnhof", "8572373", True),
        ("St Gallen", "St. Gallen", "8506302", True),
        ("Biel Bienne", "Biel/Bienne, Bahnhof/Gare", "8576391", True),
    ],
)
def test_station_match_rule(asked: str, resolved: str, resolved_id: str, *, expected: bool) -> None:
    assert station_matches(asked, resolved, resolved_id) is expected


class Capture(Transport):
    spans: list[dict[str, Any]] = []  # noqa: RUF012
    events: list[dict[str, Any]] = []  # noqa: RUF012

    def capture_envelope(self, envelope: Any) -> None:  # noqa: ANN401
        for item in envelope.items:
            if item.type == "span":
                self.spans.extend(item.payload.json["items"])
            elif item.type == "event":
                self.events.append(item.payload.json)


@pytest.fixture
def seen() -> Iterator[type[Capture]]:
    Capture.spans, Capture.events = [], []
    sentry_sdk.init(dsn="http://key@localhost/1", traces_sample_rate=1.0, transport=Capture)
    yield Capture
    sentry_sdk.get_client().close()


def lucerne_run(*, guard: bool) -> tuple[Answer, FakeAnthropic]:
    client = FakeAnthropic([claude_reply([tool_use("Lucerne")]), claude_reply([text("Lucens, 10:00.")])])
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), HAIKU, "Zug nach Lucerne?")
    return run(
        provider, HAIKU, live=False, max_usd=1.0, guard=guard, question_id="lucerne", question="Zug nach Lucerne?"
    ), client


def test_guard_on_blocks_the_wrong_station_and_raises_one_issue(seen: type[Capture]) -> None:
    answer, client = lucerne_run(guard=True)
    sentry_sdk.flush()

    sent = client.requests[1]["messages"][-2]["content"][0]["content"]
    assert "matched 'Lucerne' to 'Lucens', a different place. Retry with the station's local name." in sent
    assert answer.calls == (CallRecord("Lucerne", "Lucens", "8504121", foreign=False, blocked=True),)
    tool = next(s for s in seen.spans if s["name"] == "execute_tool search_connections")
    assert tool["attributes"]["umstieg.guard"]["value"] == "blocked"
    (event,) = seen.events
    assert event["message"] == "Station mismatch: Lucerne resolved to Lucens"
    assert event["level"] == "warning"
    assert event["fingerprint"] == ["station-mismatch", "lucerne"]
    assert event["tags"] == {"model": HAIKU, "question": "lucerne"}


def test_guard_off_sends_nothing_and_looks_healthy(seen: type[Capture]) -> None:
    answer, client = lucerne_run(guard=False)
    sentry_sdk.flush()

    assert "Lucens" in client.requests[1]["messages"][-2]["content"][0]["content"]
    assert answer.calls[0].blocked is False
    tool = next(s for s in seen.spans if s["name"] == "execute_tool search_connections")
    assert tool["attributes"]["umstieg.guard"]["value"] == "off"
    assert seen.events == []


QUESTION = {"id": "q", "question": "Zug nach Sitten?", "expected": "Sion"}


def answer_with(*resolved: str | None, blocked: bool = False) -> Answer:
    calls = tuple(
        CallRecord("x", r, None if r is None else "8500000", foreign=False, blocked=blocked) for r in resolved
    )
    return Answer("reply", 0.0, None, calls)


def judge_says(reply: str) -> Any:  # noqa: ANN401
    usage = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )
    client = FakeAnthropic([SimpleNamespace(content=[text(reply)], usage=usage)])
    return make_judge(client), client


@pytest.mark.parametrize(
    ("resolved", "label"),
    [("Sion", "right"), ("Sion, Gare", "right"), ("Sion Nord", "right"), ("Sionnet", "silent_wrong")],
)
def test_grade_right_needs_the_expected_name_as_a_word(resolved: str, label: str) -> None:
    judge, _ = judge_says("no: nothing said")
    assert grade(QUESTION, answer_with(resolved), judge).label == label


def test_grade_uses_the_last_resolved_station_and_ignores_blocked_calls() -> None:
    assert grade(QUESTION, answer_with("Turgi, Sitten", "Sion"), None).label == "right"
    assert grade(QUESTION, answer_with("Turgi, Sitten", blocked=True), None).label == "no_answer"
    assert grade(QUESTION, answer_with(None), None).label == "no_answer"


def test_grade_asks_haiku_and_keeps_the_reason() -> None:
    judge, client = judge_says("Yes: it names Turgi as a different place")
    result = grade(QUESTION, answer_with("Turgi, Sitten"), judge)
    assert (result.label, result.reason) == ("flagged", "it names Turgi as a different place")
    assert result.cost_usd == pytest.approx(0.10)
    request = client.requests[0]
    assert (request["model"], request["max_tokens"], request["output_config"]) == (HAIKU, 200, {"effort": "low"})
    judge, _ = judge_says("No: it says nothing")
    assert grade(QUESTION, answer_with("Turgi, Sitten"), judge).label == "silent_wrong"


def test_bench_counts_per_model_and_stops_at_the_cap() -> None:
    def factory(_model: str, _question: str) -> Provider:
        client = FakeAnthropic([claude_reply([tool_use("Sitten")]), claude_reply([text("Fahrt.")])])
        return AnthropicProvider(cast("anthropic.Anthropic", client), HAIKU, "q")

    judge, _ = judge_says("no: silent")
    questions = [QUESTION, {**QUESTION, "id": "q2"}]
    # The judge costs USD 0.10 per call, so the cap of 0.05 is passed after the first run.
    report = run_bench([HAIKU], questions, guard=False, max_usd=0.05, factory=factory, judge=judge)
    assert [r["grade"] for r in report["runs"]] == ["silent_wrong"]
    assert report["stopped_at_cap"] is True
    assert "stopped: the spend cap was passed" in table(report)
    assert table(report).splitlines()[1].split() == [HAIKU, "0", "0", "1", "0", "0", "0"]


def test_a_502_once_is_retried_by_the_sdk_and_then_answers() -> None:
    reply = {
        "id": "m1",
        "type": "message",
        "role": "assistant",
        "model": HAIKU,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    statuses = [502, 200]
    ok = 200

    def handler(_: object) -> Any:  # noqa: ANN401  # httpx2 is untyped here
        status = statuses.pop(0)
        return httpx2.Response(status, json=reply if status == ok else {"type": "error"})

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = anthropic.Anthropic(api_key="x", http_client=http, max_retries=RETRIES)
    turn = AnthropicProvider(client, HAIKU, "q").turn()
    assert (turn.text, statuses) == ("ok", [])


class AlwaysFails:
    def turn(self) -> Any:  # noqa: ANN401
        msg = "Provider returned error"
        raise RuntimeError(msg)

    def add_results(self, results: Any) -> None:  # noqa: ANN401
        raise NotImplementedError


def test_a_run_that_always_fails_is_graded_error_and_the_bench_goes_on(tmp_path: Path) -> None:
    def factory(model: str, _question: str) -> Provider:
        if model == "free/model:free":
            return AlwaysFails()
        client = FakeAnthropic([claude_reply([tool_use("Sitten")]), claude_reply([text("Fahrt.")])])
        return AnthropicProvider(cast("anthropic.Anthropic", client), HAIKU, "q")

    judge, _ = judge_says("no: silent")
    out = tmp_path / "bench.json"
    report = run_bench(
        ["free/model:free", HAIKU], [QUESTION], guard=False, max_usd=1.0, factory=factory, judge=judge, out=out
    )
    assert [r["grade"] for r in report["runs"]] == ["error", "silent_wrong"]
    assert report["runs"][0]["reason"] == "RuntimeError: Provider returned error"
    assert json.loads(out.read_text("utf-8")) == report
    assert table(report).splitlines()[1].split() == ["free/model:free", "0", "0", "0", "0", "1", "0"]


class PaidThenFails:
    def __init__(self, *, fail: bool = True) -> None:
        self.n = 0
        self.fail = fail

    def turn(self) -> Turn:
        self.n += 1
        if self.n == 1:
            return Turn("", [ToolCall("t1", "Zurich", "Sitten")], 0.40)
        if self.fail:
            msg = "502"
            raise RuntimeError(msg)
        return Turn("done", [], 0.05)

    def add_results(self, results: object) -> None:
        pass


def test_a_run_failing_after_a_paid_turn_still_counts_its_cost_against_the_cap() -> None:
    questions = [{"id": f"q{i}", "question": "x", "expected": "Sion"} for i in range(3)]

    def judge(*_: str) -> Verdict:
        pytest.fail("not reached")

    report = run_bench(
        [HAIKU], questions, guard=False, max_usd=0.50, factory=lambda _m, _q: PaidThenFails(), judge=judge
    )
    assert [r["grade"] for r in report["runs"]] == ["error", "unjudged"]
    assert report["spent_usd"] == pytest.approx(0.80)
    assert report["stopped_at_cap"] is True
    assert report["runs"][0]["cost_usd"] == pytest.approx(0.40)


def test_a_failing_judge_keeps_the_answer_and_its_cost() -> None:
    def broken(*_: str) -> Verdict:
        msg = "judge down"
        raise RuntimeError(msg)

    report = run_bench(
        [HAIKU],
        [{"id": "q", "question": "x", "expected": "Lausanne"}],
        guard=False,
        max_usd=5,
        factory=lambda _m, _q: PaidThenFails(fail=False),
        judge=broken,
    )
    assert report["runs"][0]["grade"] == "error"
    assert report["runs"][0]["answer"] == "done"
    assert report["spent_usd"] == pytest.approx(0.45)
    assert report["runs"][0]["cost_usd"] == pytest.approx(0.45)


@pytest.mark.parametrize(
    ("question", "asked", "expected"),
    [
        ("Next train to Vivis?", "Visp", True),
        ("Next train to Vivis?", "Vivis", False),
        ("Nächster Zug nach Genf", "Genève", True),
        ("train to St. Gallen", "St Gallen", False),
    ],
)
def test_renamed_is_true_when_the_asked_name_is_not_in_the_question(
    question: str, asked: str, *, expected: bool
) -> None:
    assert is_renamed(question, asked) is expected


def test_renamed_is_on_the_span_and_the_call_record_and_counted_in_the_table(seen: type[Capture]) -> None:
    client = FakeAnthropic([claude_reply([tool_use("Luzern")]), claude_reply([text("Luzern, 10:00.")])])
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), HAIKU, "Zug nach Lucerne?")
    answer = run(provider, HAIKU, live=False, max_usd=1.0, question="Zug nach Lucerne?")
    sentry_sdk.flush()

    tool = next(s for s in seen.spans if s["name"] == "execute_tool search_connections")
    assert tool["attributes"]["umstieg.renamed"]["value"] is True
    assert answer.calls[0].renamed is True
    report = {
        "guard": "off",
        "spent_usd": 0.0,
        "stopped_at_cap": False,
        "runs": [{"model": "m", "grade": "right", "calls": [asdict(c) for c in answer.calls]}],
    }
    assert table(report).splitlines()[1].split() == ["m", "1", "0", "0", "0", "0", "1"]


def mock_claude(content: list[dict[str, Any]]) -> anthropic.Anthropic:
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": HAIKU,
        "stop_reason": "end_turn" if content[0]["type"] == "text" else "tool_use",
        "stop_sequence": None,
        "content": content,
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }
    http = httpx2.Client(transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body)))
    return anthropic.Anthropic(api_key="x", http_client=http)


def test_each_run_is_its_own_trace_and_conversation_and_the_judge_is_apart(seen: type[Capture]) -> None:
    def factory(model: str, question: str) -> Provider:
        return AnthropicProvider(mock_claude([{"type": "text", "text": "Fahrt."}]), model, question)

    run_bench(
        [HAIKU],
        [QUESTION, {**QUESTION, "id": "q2"}],
        guard=False,
        max_usd=5.0,
        factory=factory,
        judge=make_judge(mock_claude([{"type": "text", "text": "no: silent"}])),
    )
    sentry_sdk.flush()

    agents = [s for s in seen.spans if s["name"] == "invoke_agent umstieg"]
    assert len({s["trace_id"] for s in agents}) == len(agents) > 1
    conversations: list[str] = []
    for agent in agents:
        run_spans = [s for s in seen.spans if s["trace_id"] == agent["trace_id"]]
        gen_ai = [s for s in run_spans if s["attributes"]["sentry.op"]["value"].startswith("gen_ai.")]
        assert len(gen_ai) > 1
        ids = {s["attributes"]["gen_ai.conversation.id"]["value"] for s in gen_ai}
        assert len(ids) == 1
        conversations.append(ids.pop())
    assert conversations[0] != conversations[1]
    assert conversations[0].startswith("q-off-claude-haiku-5-5-")
    # The fake provider never calls a tool, so the bench does not ask the judge: call it directly.
    verdict = make_judge(mock_claude([{"type": "text", "text": "yes: warned"}]))("q", "Sitten", "a")
    sentry_sdk.flush()
    judge_root = next(s for s in seen.spans if s["name"] == "invoke_agent judge")
    assert judge_root["trace_id"] not in {a["trace_id"] for a in agents}
    assert judge_root["attributes"]["gen_ai.agent.name"]["value"] == "judge"
    chat = next(s for s in seen.spans if s["trace_id"] == judge_root["trace_id"] and s["name"].startswith("chat"))
    assert chat["parent_span_id"] == judge_root["span_id"]
    assert not [
        s for s in seen.spans if s["trace_id"] == judge_root["trace_id"] and "gen_ai.conversation.id" in s["attributes"]
    ]
    assert verdict.warns is True
