"""Offline tests: fake clients, no keys, no network."""

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

from umstieg.agent import AnthropicProvider, OpenRouterProvider, make_provider, run
from umstieg.search import search_connections

if TYPE_CHECKING:
    from collections.abc import Iterator

    import anthropic
    import openai


class Block(SimpleNamespace):
    def model_dump(self, **_: object) -> dict[str, Any]:
        return dict(vars(self))


def tool_use(destination: str, call_id: str = "t1") -> Block:
    return Block(
        type="tool_use",
        id=call_id,
        name="search_connections",
        input={"origin": "Zürich HB", "destination": destination},
    )


def claude_reply(content: list[Block], *, input_tokens: int = 100, output_tokens: int = 10) -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )
    return SimpleNamespace(content=content, usage=usage)


class FakeAnthropic:
    def __init__(self, replies: list[SimpleNamespace]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> SimpleNamespace:  # noqa: ANN401
        self.requests.append(kwargs)
        return self.replies.pop(0)


def text(words: str) -> Block:
    return Block(type="text", text=words)


class Capture(Transport):
    items: list[dict[str, Any]] = []  # noqa: RUF012

    def capture_envelope(self, envelope: Any) -> None:  # noqa: ANN401
        for item in envelope.items:
            if item.type == "span":
                self.items.extend(item.payload.json["items"])


@pytest.fixture
def spans() -> Iterator[list[dict[str, Any]]]:
    Capture.items = []
    sentry_sdk.init(dsn="http://key@localhost/1", traces_sample_rate=1.0, transport=Capture)
    yield Capture.items
    sentry_sdk.get_client().close()


def test_replay_marks_the_station_the_reply_arrives_at() -> None:
    result = search_connections("Zürich HB", "Lucerne", live=False)
    assert (result.resolved, result.resolved_id, result.foreign, result.miss) == ("Lucens", "8504121", False, False)
    assert result.payload["connections"][0]["to"] == "Lucens"


def test_replay_flags_a_foreign_station() -> None:
    result = search_connections("Zürich HB", "Neuenburg", live=False)
    assert (result.resolved, result.foreign) == ("Neuenburg(Baden)", True)


@pytest.mark.parametrize("destination", ["Atlantis", "Mailand"])
def test_replay_miss_says_no_connection_found(destination: str) -> None:
    result = search_connections("Zürich HB", destination, live=False)
    assert result.miss
    assert result.foreign is None
    assert result.payload["note"] == "no connection found"


def test_claude_run_traces_the_wrong_station(spans: list[dict[str, Any]]) -> None:
    client = FakeAnthropic([claude_reply([tool_use("Neuenburg")]), claude_reply([text("Fahrt nach Neuenburg.")])])
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), "claude-haiku-5-5", "Zug nach Neuenburg?")
    answer = run(provider, "claude-haiku-5-5", live=False, max_usd=0.05)
    sentry_sdk.flush()

    assert answer.text == "Fahrt nach Neuenburg."
    assert client.requests[0]["output_config"] == {"effort": "low"}
    assert client.requests[0]["thinking"] == {"type": "disabled"}
    by_name = {s["name"]: s["attributes"] for s in spans}
    tool = by_name["execute_tool search_connections"]
    assert {k: tool[k]["value"] for k in tool if k.startswith("umstieg.")} == {
        "umstieg.asked": "Neuenburg",
        "umstieg.miss": False,
        "umstieg.resolved": "Neuenburg(Baden)",
        "umstieg.resolved_id": "8030446",
        "umstieg.foreign": True,
    }
    assert tool["sentry.op"]["value"] == "gen_ai.execute_tool"
    assert by_name["invoke_agent umstieg"]["sentry.op"]["value"] == "gen_ai.invoke_agent"
    assert len({s["trace_id"] for s in spans}) == 1
    assert not [k for s in spans for k in s["attributes"] if k.startswith("gen_ai.cost")]


def test_a_miss_is_marked_on_the_span(spans: list[dict[str, Any]]) -> None:
    client = FakeAnthropic([claude_reply([tool_use("Atlantis")]), claude_reply([text("Nichts gefunden.")])])
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), "claude-haiku-5-5", "Zug nach Atlantis?")
    run(provider, "claude-haiku-5-5", live=False, max_usd=0.05)
    sentry_sdk.flush()

    tool = next(s["attributes"] for s in spans if s["name"] == "execute_tool search_connections")
    assert tool["umstieg.miss"]["value"] is True
    assert "umstieg.resolved" not in tool
    assert "no connection found" in json.dumps(client.requests[1]["messages"][-2])


def test_claude_run_stops_before_the_next_call_once_over_budget() -> None:
    # 1M input tokens on Haiku cost USD 0.10, above the 0.05 limit.
    client = FakeAnthropic([claude_reply([tool_use("Sion")], input_tokens=1_000_000), claude_reply([text("never")])])
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), "claude-haiku-5-5", "Zug nach Sitten?")
    answer = run(provider, "claude-haiku-5-5", live=False, max_usd=0.05)
    assert answer.stopped == "budget"
    assert answer.cost_usd == pytest.approx(0.10, abs=1e-4)
    assert len(client.requests) == 1


@pytest.mark.parametrize(("model", "price_in"), [("claude-sonnet-5-5", 2.0), ("claude-opus-5-5", 4.0)])
def test_cost_uses_the_model_price(model: str, price_in: float) -> None:
    client = FakeAnthropic([claude_reply([text("ok")], input_tokens=1_000_000, output_tokens=0)])
    answer = run(AnthropicProvider(cast("anthropic.Anthropic", client), model, "q"), model, live=False, max_usd=99)
    assert answer.cost_usd == pytest.approx(price_in)


def test_openrouter_run_uses_the_same_tool_and_costs_nothing() -> None:
    def completion(message: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class Message(SimpleNamespace):
        def model_dump(self, **_: object) -> dict[str, Any]:
            return {"role": "assistant", "content": self.content}

    call = SimpleNamespace(
        type="function",
        id="c1",
        function=SimpleNamespace(
            name="search_connections",
            arguments='{"origin": "Zürich HB", "destination": "Sitten"}',
        ),
    )
    replies = [
        completion(Message(content=None, tool_calls=[call])),
        completion(Message(content="Sion, 10:00.", tool_calls=None)),
    ]
    requests: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> SimpleNamespace:  # noqa: ANN401
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return replies.pop(0)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenRouterProvider(cast("openai.OpenAI", client), "x/y:free", "Zug nach Sitten?")
    answer = run(provider, "x/y:free", live=False, max_usd=0.0)

    assert (answer.text, answer.cost_usd, answer.stopped) == ("Sion, 10:00.", 0.0, None)
    assert requests[0]["tools"][0]["function"]["name"] == "search_connections"
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert "Turgi, Sitten" in requests[1]["messages"][-1]["content"]


def test_make_provider_routes_by_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    assert isinstance(make_provider("claude-haiku-5-5", "q"), AnthropicProvider)
    assert isinstance(make_provider("vendor/model:free", "q"), OpenRouterProvider)
    with pytest.raises(ValueError, match=":free"):
        make_provider("vendor/model", "q")
