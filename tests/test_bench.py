"""Offline tests for the guard and the bench: fake clients, no keys, no network."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport
from test_agent import FakeAnthropic, claude_reply, text, tool_use

from umstieg.agent import Answer, AnthropicProvider, Provider, run
from umstieg.bench import grade, make_judge, run_bench, table
from umstieg.guard import CallRecord, station_matches

if TYPE_CHECKING:
    from collections.abc import Iterator

    import anthropic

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
    return run(provider, HAIKU, live=False, max_usd=1.0, guard=guard, question_id="lucerne"), client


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
    assert table(report).splitlines()[1].split() == [HAIKU, "0", "0", "1", "0"]
