"""Offline tests: fake clients, no keys, no network."""

import json
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anthropic
import httpx2
import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

from umstieg.agent import RETRIES, Answer, AnthropicProvider, OpenRouterProvider, RunFailed, make_provider, run
from umstieg.cli import main
from umstieg.search import search_connections

if TYPE_CHECKING:
    from collections.abc import Iterator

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


@pytest.mark.parametrize(
    "origin",
    ["", "Zürich", "Zürich HB", "Zürich Hauptbahnhof", "Zürich Hbf", "Zuerich", "Zurich main station", "Zurich, HB"],
)
def test_replay_accepts_the_aliases_of_the_recorded_origin(origin: str) -> None:
    assert not search_connections(origin, "Sitten", live=False).miss


def test_replay_rejects_a_one_letter_origin() -> None:
    assert search_connections("Z", "Sitten", live=False).miss


def test_replay_with_another_origin_is_a_miss() -> None:
    assert search_connections("Genève", "Bern", live=False).miss
    assert not search_connections("Zurich", "Sion", live=False).miss


@pytest.mark.parametrize("model", ["claude-opus-4-1", "claude-3-haiku-20240307", "claude-sonnet-4-5"])
def test_unpriced_claude_ids_are_refused(model: str) -> None:
    with pytest.raises(ValueError, match="no price"):
        AnthropicProvider(cast("anthropic.Anthropic", object()), model, "q")


def test_live_search_calls_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    body = json.dumps(
        {
            "connections": [
                {
                    "from": {"station": {"name": "Genève", "id": "8501008"}, "departure": "d"},
                    "to": {"station": {"name": "Bern", "id": "8507000"}, "arrival": "a"},
                    "duration": "01d",
                    "transfers": 0,
                },
            ],
        },
    )

    def get(url: str, **kwargs: Any) -> SimpleNamespace:  # noqa: ANN401  # mirrors httpx.get
        seen.update(url=url, **kwargs)
        return SimpleNamespace(text=body, raise_for_status=lambda: None)

    monkeypatch.setattr("umstieg.search.httpx.get", get)
    result = search_connections("Genève", "Bern", live=True)
    assert seen["params"] == {"limit": 1, "from": "Genève", "to": "Bern"}
    assert (result.resolved, result.foreign) == ("Bern", False)


def test_cli_routes_ask_to_run_and_inits_sentry_only_with_a_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fake_provider(model: str, question: str) -> Any:  # noqa: ANN401  # stands in for a Provider
        return (model, question)

    def fake_init(**kwargs: Any) -> None:  # noqa: ANN401
        calls.setdefault("init", kwargs)

    monkeypatch.setattr("umstieg.agent.make_provider", fake_provider)

    def fake_run(provider: object, model: str, **kwargs: Any) -> Answer:  # noqa: ANN401
        calls.update(provider=provider, model=model, **kwargs)
        return Answer("hi", 0.0)

    monkeypatch.setattr("umstieg.agent.run", fake_run)
    monkeypatch.setattr("umstieg.cli.sentry_sdk.init", fake_init)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setattr("sys.argv", ["umstieg", "ask", "q?", "--model", "claude-haiku-5-5"])
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    main()
    assert calls == {
        "provider": ("claude-haiku-5-5", "q?"),
        "model": "claude-haiku-5-5",
        "live": False,
        "max_usd": 0.05,
        "guard": True,
        "question": "q?",
    }
    monkeypatch.setattr("sys.argv", ["umstieg", "ask", "q?", "--model", "claude-haiku-5-5", "--guard", "off"])
    main()
    assert calls["guard"] is False
    monkeypatch.setenv("SENTRY_DSN", "http://k@localhost/1")
    main()
    assert calls["init"]["dsn"] == "http://k@localhost/1"


def test_real_sdks_give_one_trace_with_chat_and_tool_spans(spans: list[dict[str, Any]]) -> None:
    claude_replies: list[dict[str, Any]] = [
        {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "content": [
                {"type": "tool_use", "id": "t1", "name": "search_connections", "input": tool_use("Sion").input},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 10},
        },
        {
            "id": "m2",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 100, "output_tokens": 10},
        },
    ]

    def handler(_: object) -> Any:  # noqa: ANN401  # httpx2 is untyped here
        return httpx2.Response(200, json=claude_replies.pop(0))

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = anthropic.Anthropic(api_key="x", http_client=http)
    run(AnthropicProvider(client, "claude-haiku-5-5", "q"), "claude-haiku-5-5", live=False, max_usd=1)
    sentry_sdk.flush()

    root = next(s for s in spans if s["name"] == "invoke_agent umstieg")
    others = [s for s in spans if s["attributes"]["sentry.op"]["value"].startswith("gen_ai.") and s is not root]
    ops = sorted(s["attributes"]["sentry.op"]["value"] for s in others)
    assert ops == ["gen_ai.chat", "gen_ai.chat", "gen_ai.execute_tool"]
    assert {s["parent_span_id"] for s in others} == {root["span_id"]}


def test_claude_run_traces_the_wrong_station(spans: list[dict[str, Any]]) -> None:
    client = FakeAnthropic([claude_reply([tool_use("Neuenburg")]), claude_reply([text("Fahrt nach Neuenburg.")])])
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), "claude-haiku-5-5", "Zug nach Neuenburg?")
    answer = run(provider, "claude-haiku-5-5", live=False, max_usd=0.05, question="Zug nach Neuenburg?")
    sentry_sdk.flush()

    assert answer.text == "Fahrt nach Neuenburg."
    assert client.requests[0]["output_config"] == {"effort": "low"}
    assert "thinking" not in client.requests[0]
    by_name = {s["name"]: s["attributes"] for s in spans}
    tool = by_name["execute_tool search_connections"]
    assert {k: tool[k]["value"] for k in tool if k.startswith("umstieg.")} == {
        "umstieg.asked": "Neuenburg",
        "umstieg.miss": False,
        "umstieg.resolved": "Neuenburg(Baden)",
        "umstieg.resolved_id": "8030446",
        "umstieg.foreign": True,
        "umstieg.guard": "off",
        "umstieg.renamed": False,
    }
    assert tool["sentry.op"]["value"] == "gen_ai.execute_tool"
    assert by_name["invoke_agent umstieg"]["sentry.op"]["value"] == "gen_ai.invoke_agent"
    root = next(s for s in spans if s["name"] == "invoke_agent umstieg")
    assert next(s for s in spans if s["name"] == "execute_tool search_connections")["parent_span_id"] == root["span_id"]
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


def test_malformed_tool_arguments_go_back_to_the_model_as_an_error() -> None:
    bad = SimpleNamespace(type="function", id="c1", function=SimpleNamespace(arguments="{origin: Bern"))
    sent: list[list[dict[str, Any]]] = []
    messages = [SimpleNamespace(content=None, tool_calls=[bad]), SimpleNamespace(content="Sorry.", tool_calls=None)]

    def create(**kwargs: Any) -> SimpleNamespace:  # noqa: ANN401
        sent.append(list(kwargs["messages"]))
        message = messages.pop(0)
        message.model_dump = lambda **_: {"role": "assistant", "content": message.content}  # pyright: ignore[reportUnknownLambdaType]  # fake method
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenRouterProvider(cast("openai.OpenAI", client), "x/y:free", "Zug nach Bern?")
    answer = run(provider, "x/y:free", live=False, max_usd=0.0)

    assert answer.text == "Sorry."
    assert answer.calls == ()
    assert "Invalid arguments, send JSON with origin and destination." in sent[1][-1]["content"]


def test_make_provider_routes_by_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    assert isinstance(make_provider("claude-haiku-5-5", "q"), AnthropicProvider)
    assert isinstance(make_provider("vendor/model:free", "q"), OpenRouterProvider)
    with pytest.raises(ValueError, match=":free"):
        make_provider("vendor/model", "q")


def _empty_reply_client(replies: list[SimpleNamespace]) -> tuple[Any, list[int]]:
    attempts: list[int] = []

    def create(**_: Any) -> SimpleNamespace:  # noqa: ANN401
        attempts.append(1)
        return replies.pop(0) if replies else SimpleNamespace(choices=None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), attempts


def test_an_empty_reply_is_retried_then_answered() -> None:
    message = SimpleNamespace(content="Hi.", tool_calls=None)
    message.model_dump = lambda **_: {"role": "assistant", "content": "Hi."}  # pyright: ignore[reportUnknownLambdaType]  # fake method
    client, attempts = _empty_reply_client(
        [SimpleNamespace(choices=None), SimpleNamespace(choices=[SimpleNamespace(message=message)])]
    )
    provider = OpenRouterProvider(cast("openai.OpenAI", client), "x/y:free", "q")

    assert run(provider, "x/y:free", live=False, max_usd=0.0).text == "Hi."
    assert len(attempts) == len(["bad", "good"])


def test_an_always_empty_reply_fails_after_the_retries() -> None:
    client, attempts = _empty_reply_client([])
    provider = OpenRouterProvider(cast("openai.OpenAI", client), "x/y:free", "q")

    with pytest.raises(RunFailed) as failed:
        run(provider, "x/y:free", live=False, max_usd=0.0)
    assert str(failed.value.__cause__) == "empty reply from provider"
    assert len(attempts) == RETRIES + 1


def _guard_verdicts(spans: list[dict[str, Any]], *asked: str, question: str = "q", guard: bool = True) -> list[str]:
    replies = [claude_reply([tool_use(a, f"t{i}")]) for i, a in enumerate(asked)] + [claude_reply([text("ok")])]
    provider = AnthropicProvider(cast("anthropic.Anthropic", FakeAnthropic(replies)), "claude-haiku-5-5", question)
    run(provider, "claude-haiku-5-5", live=False, max_usd=0.05, guard=guard, question=question)
    sentry_sdk.flush()
    return [s["attributes"]["umstieg.guard"]["value"] for s in spans if s["name"] == "execute_tool search_connections"]


def test_a_blocked_station_stays_blocked_when_retried_by_its_own_name(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Sitten", "Turgi, Sitten") == ["blocked", "blocked"]


def test_an_exonym_block_then_the_local_name_passes(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Milan", "Milano Centrale") == ["blocked", "on"]


def test_vivis_then_visp_stays_blocked(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Vivis", "Visp") == ["blocked", "blocked"]


def test_martinach_then_martinet_stays_blocked(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Martinach", "Martinet") == ["blocked", "blocked"]


def test_geneva_then_geneve_passes(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Geneva", "Genève") == ["blocked", "on"]


def test_an_unlisted_foreign_name_stays_blocked_on_the_local_retry(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Bienne", "Biel") == ["blocked", "blocked"]


def test_a_wrong_station_retried_by_the_local_name_passes_sitten_then_sion(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Sitten", "Sion") == ["blocked", "on"]


def test_a_correct_retry_still_passes(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Lucerne", "Luzern") == ["blocked", "on"]


def test_a_leading_fragment_of_a_refused_name_stays_blocked_sitten_then_turgi(spans: list[dict[str, Any]]) -> None:
    question = "Ich bin in Zürich HB. Nächster Zug nach Sitten?"
    assert _guard_verdicts(spans, "Sitten", "Turgi", question=question) == ["blocked", "blocked"]


def test_a_leading_fragment_of_a_refused_name_stays_blocked_delsberg_then_laufen(spans: list[dict[str, Any]]) -> None:
    question = "Ich bin in Zürich HB. Nächste Verbindung nach Delsberg?"
    assert _guard_verdicts(spans, "Delsberg", "Laufen", question=question) == ["blocked", "blocked"]


def test_a_shorter_form_of_the_refused_request_passes_basel_hb_then_basel(spans: list[dict[str, Any]]) -> None:
    question = "Je suis à Zürich HB. Prochain train pour Bâle ?"
    assert _guard_verdicts(spans, "Basel HB", "Basel", question=question) == ["blocked", "on"]


def test_after_sitten_is_refused_sion_passes(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Sitten", "Sion", question="nach Sitten?") == ["blocked", "on"]


def test_a_fragment_the_user_named_passes(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Sitten", "Turgi", question="nach Sitten und Turgi?") == ["blocked", "on"]


def test_guard_off_blocks_nothing(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Sitten", "Turgi", question="nach Sitten?", guard=False) == ["off", "off"]


def test_a_fragment_block_names_the_first_request() -> None:
    CaptureEvents.events = []
    sentry_sdk.init(dsn="http://key@localhost/1", transport=CaptureEvents)
    client = FakeAnthropic(
        [claude_reply([tool_use("Sitten", "t0")]), claude_reply([tool_use("Turgi", "t1")]), claude_reply([text("ok")])]
    )
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), "claude-haiku-5-5", "nach Sitten?")
    run(provider, "claude-haiku-5-5", live=False, max_usd=0.05, guard=True, question="nach Sitten?")
    sentry_sdk.flush()
    sentry_sdk.get_client().close()
    messages = cast("list[dict[str, Any]]", client.requests[2]["messages"])
    blocks = [b for m in messages if isinstance(m["content"], list) for b in cast("list[dict[str, Any]]", m["content"])]
    errors = [json.loads(b["content"])["error"] for b in blocks if b.get("type") == "tool_result"]
    assert errors[1] == (
        "'Turgi, Sitten' is the station the timetable picked for 'Sitten', and it is a different place. "
        "Retry with the local name of 'Sitten'."
    )
    assert CaptureEvents.events[1]["message"] == "Station mismatch: Sitten resolved to Turgi, Sitten (retried as Turgi)"


class CaptureEvents(Transport):
    events: list[dict[str, Any]] = []  # noqa: RUF012

    def capture_envelope(self, envelope: Any) -> None:  # noqa: ANN401
        self.events.extend(item.payload.json for item in envelope.items if item.type == "event")


def _repeat_block_run() -> FakeAnthropic:
    CaptureEvents.events = []
    sentry_sdk.init(dsn="http://key@localhost/1", transport=CaptureEvents)
    client = FakeAnthropic(
        [
            claude_reply([tool_use("Sitten", "t0")]),
            claude_reply([tool_use("Turgi, Sitten", "t1")]),
            claude_reply([text("ok")]),
        ]
    )
    provider = AnthropicProvider(cast("anthropic.Anthropic", client), "claude-haiku-5-5", "q")
    run(provider, "claude-haiku-5-5", live=False, max_usd=0.05, guard=True)
    sentry_sdk.flush()
    sentry_sdk.get_client().close()
    return client


def test_a_repeat_block_error_names_the_first_request() -> None:
    client = _repeat_block_run()
    messages = cast("list[dict[str, Any]]", client.requests[2]["messages"])
    blocks = [b for m in messages if isinstance(m["content"], list) for b in cast("list[dict[str, Any]]", m["content"])]
    errors = [json.loads(b["content"])["error"] for b in blocks if b.get("type") == "tool_result"]
    assert "Turgi, Sitten" in errors[0]
    assert errors[1] == (
        "'Turgi, Sitten' is the station the timetable picked for 'Sitten', and it is a different place. "
        "Retry with the local name of 'Sitten'."
    )


def test_a_repeat_block_warning_joins_the_first_blocks_issue() -> None:
    _repeat_block_run()
    first, repeat = CaptureEvents.events
    assert first["fingerprint"] == repeat["fingerprint"] == ["station-mismatch", "sitten"]
    assert first["message"] == "Station mismatch: Sitten resolved to Turgi, Sitten"
    assert repeat["message"] == "Station mismatch: Sitten resolved to Turgi, Sitten (retried as Turgi, Sitten)"


def test_the_block_memory_is_per_run(spans: list[dict[str, Any]]) -> None:
    assert _guard_verdicts(spans, "Sitten") == ["blocked"]
    spans.clear()
    assert _guard_verdicts(spans, "Turgi, Sitten") == ["on"]


@pytest.mark.parametrize(
    ("place", "line"),
    [
        ("Lucerne", "the timetable picks Lucens (8504121), guard blocked"),
        ("Luzern", "the timetable picks Luzern ("),
    ],
)
def test_locate_prints_station_id_and_guard_verdict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], place: str, line: str
) -> None:
    monkeypatch.setattr("sys.argv", ["umstieg", "locate", place])
    main()
    out = capsys.readouterr().out
    assert line in out
    assert ("guard passed" in out) == (place == "Luzern")


def test_locate_without_recording_exits_with_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["umstieg", "locate", "Nowhereville"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value.code).startswith(
        "No recording for Nowhereville. Try --live. Recorded places include Lucerne"
    )


@pytest.mark.parametrize(
    ("place", "verdict"),
    [("Geneva", "blocked, a retry as Genève would pass"), ("Lucerne", "blocked")],
)
def test_locate_says_when_a_local_name_would_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], place: str, verdict: str
) -> None:
    monkeypatch.setattr("sys.argv", ["umstieg", "locate", place])
    main()
    assert capsys.readouterr().out.endswith(f"guard {verdict}\n")


def test_locate_with_a_recording_but_no_connection_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["umstieg", "locate", "Zurich"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == "The recording for Zurich holds no connection from Zürich HB. Try --live."


def test_locate_does_not_load_the_model_sdks() -> None:
    code = "import sys, umstieg.cli; print([m for m in ('anthropic', 'openai') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize(
    ("argv", "missing"),
    [
        (["ask", "q", "--model", "claude-haiku-5-5"], "ANTHROPIC_API_KEY"),
        (["ask", "q", "--model", "liquid/lfm-3-1.7b:free"], "OPENROUTER_API_KEY"),
        (["bench", "--models", "claude-haiku-5-5", "--guard", "on", "--out", "x.json"], "ANTHROPIC_API_KEY"),
    ],
)
def test_a_missing_key_is_named_before_any_call(monkeypatch: pytest.MonkeyPatch, argv: list[str], missing: str) -> None:
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("sys.argv", ["umstieg", *argv])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == f"Set {missing} in .env and run with --env-file .env."


def test_an_unknown_model_id_is_refused_with_the_accepted_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["umstieg", "ask", "q", "--model", "gpt-5"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert "Unknown model gpt-5" in str(stopped.value.code)


def test_bench_exits_non_zero_when_every_run_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    report: dict[str, Any] = {
        "guard": "on",
        "spent_usd": 0.0,
        "stopped_at_cap": False,
        "runs": [{"model": "m", "grade": "error", "calls": []}],
    }

    def fake_bench(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return report

    monkeypatch.setattr("umstieg.bench.run_bench", fake_bench)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setattr(
        "sys.argv", ["umstieg", "bench", "--models", "claude-haiku-5-5", "--guard", "on", "--out", "x.json"]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == "Every run failed."
