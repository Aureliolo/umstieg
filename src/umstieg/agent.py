"""The tool loop for both providers, traced as one invoke_agent span with an execute_tool span per call."""

import json
import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import anthropic
import openai
import sentry_sdk
from sentry_sdk.consts import OP, SPANDATA

from umstieg.guard import (
    CallRecord,
    is_exonym_of,
    is_leading_part,
    is_renamed,
    mismatch_error,
    report_mismatch,
    station_matches,
)
from umstieg.search import TOOL_DESCRIPTION, TOOL_NAME, TOOL_SCHEMA, search_connections

if TYPE_CHECKING:
    from collections.abc import Generator

SYSTEM = (
    "You are a Swiss train travel assistant. Use search_connections to answer. Reply briefly in the user's language. "
    "If the user names no origin, use Zürich HB."
)
MAX_TURNS = 6
INVALID_ARGUMENTS = "Invalid arguments, send JSON with origin and destination."
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# USD per million tokens, input and output.
PRICES = {"haiku": (0.10, 0.50), "sonnet": (2.0, 10.0), "opus": (4.0, 20.0)}
CACHE_READ, CACHE_WRITE = 0.1, 1.25
# The SDKs retry 408, 409, 429 and 5xx (so 502 and 503) with backoff.
RETRIES = 4


class EmptyReplyError(Exception):
    def __init__(self) -> None:
        super().__init__("empty reply from provider")


@dataclass(frozen=True)
class ToolCall:
    id: str
    origin: str
    destination: str
    error: str | None = None


@dataclass(frozen=True)
class Turn:
    text: str
    calls: list[ToolCall]
    cost_usd: float


@dataclass(frozen=True)
class Answer:
    text: str
    cost_usd: float
    stopped: str | None = None
    calls: tuple[CallRecord, ...] = ()


class Provider(Protocol):
    def turn(self) -> Turn: ...

    def add_results(self, results: list[tuple[ToolCall, str]]) -> None: ...


def price_of(model: str) -> tuple[float, float]:
    for family, price in PRICES.items():
        if model == f"claude-{family}-5-5":
            return price
    msg = f"no price for {model}"
    raise ValueError(msg)


def usage_cost(price: tuple[float, float], use: Any) -> float:  # noqa: ANN401
    price_in, price_out = price
    return (
        use.input_tokens * price_in
        + use.output_tokens * price_out
        + (use.cache_read_input_tokens or 0) * price_in * CACHE_READ
        + (use.cache_creation_input_tokens or 0) * price_in * CACHE_WRITE
    ) / 1e6


class AnthropicProvider:
    def __init__(self, client: anthropic.Anthropic, model: str, question: str) -> None:
        self._client = client
        self._model = model
        self._price = price_of(model)
        self._messages: list[Any] = [{"role": "user", "content": question}]

    def turn(self) -> Turn:
        reply = self._client.messages.create(
            model=self._model,
            max_tokens=4000,
            system=SYSTEM,
            tools=[{"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA}],
            messages=self._messages,
            output_config={"effort": "low"},
        )
        self._messages.append(
            {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in reply.content]},
        )
        use = reply.usage
        cost = usage_cost(self._price, use)
        text = " ".join(b.text for b in reply.content if b.type == "text")
        calls = [
            ToolCall(b.id, str(args.get("origin", "")), str(args.get("destination", "")))
            for b in reply.content
            if b.type == "tool_use"
            for args in [cast("dict[str, Any]", b.input)]
        ]
        return Turn(text, calls, cost)

    def add_results(self, results: list[tuple[ToolCall, str]]) -> None:
        blocks = [{"type": "tool_result", "tool_use_id": call.id, "content": content} for call, content in results]
        self._messages.append({"role": "user", "content": blocks})


class OpenRouterProvider:
    def __init__(self, client: openai.OpenAI, model: str, question: str) -> None:
        self._client = client
        self._model = model
        self._messages: list[Any] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]

    def turn(self) -> Turn:
        for _ in range(RETRIES + 1):
            reply = self._client.chat.completions.create(
                model=self._model,
                max_tokens=3000,
                messages=self._messages,
                tools=[
                    {
                        "type": "function",
                        "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA},
                    },
                ],
            )
            if reply.choices:
                break
        else:
            raise EmptyReplyError
        message = reply.choices[0].message
        self._messages.append(message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
        calls = [_openrouter_call(c.id, c.function.arguments) for c in message.tool_calls or [] if c.type == "function"]
        return Turn(message.content or "", calls, 0.0)

    def add_results(self, results: list[tuple[ToolCall, str]]) -> None:
        self._messages.extend(
            {"role": "tool", "tool_call_id": call.id, "content": content} for call, content in results
        )


def _openrouter_call(call_id: str, raw: str | None) -> ToolCall:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, dict):
        return ToolCall(call_id, "", "", INVALID_ARGUMENTS)
    args = cast("dict[str, Any]", parsed)
    return ToolCall(call_id, str(args.get("origin", "")), str(args.get("destination", "")))


def make_provider(model: str, question: str) -> Provider:
    if model.startswith("claude-"):
        return AnthropicProvider(anthropic.Anthropic(max_retries=RETRIES), model, question)
    if not model.endswith(":free"):
        msg = "only claude- ids and OpenRouter ids ending :free are accepted"
        raise ValueError(msg)
    return OpenRouterProvider(
        openai.OpenAI(base_url=OPENROUTER_URL, api_key=os.environ["OPENROUTER_API_KEY"], max_retries=RETRIES),
        model,
        question,
    )


def _execute(  # noqa: PLR0913
    call: ToolCall,
    *,
    live: bool,
    guard: bool,
    model: str,
    question_id: str,
    question: str,
    records: list[CallRecord],
    refused: dict[str, tuple[str, str]],
) -> str:
    if call.error:
        return json.dumps({"error": call.error})
    with sentry_sdk.start_span(
        name=f"execute_tool {TOOL_NAME}",
        attributes={
            "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
            SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
            SPANDATA.GEN_AI_TOOL_NAME: TOOL_NAME,
            "umstieg.asked": call.destination,
        },
    ) as span:
        renamed = is_renamed(question, call.destination)
        span.set_attribute("umstieg.renamed", renamed)
        result = search_connections(call.origin, call.destination, live=live)
        # A refused id stays refused, and so does a new name the model coins from the leading words of a
        # refused station's name (Turgi from "Turgi, Sitten"). Except an exonym block (Milan -> Milano),
        # which may retry by the local name. A shorter form of the first request (Basel HB, then Basel) is no coinage.
        fragment_of = next(
            (
                (asked, name)
                for asked, name in refused.values()
                if renamed and is_leading_part(call.destination, name) and not is_leading_part(call.destination, asked)
            ),
            None,
        )
        blocked = (
            guard
            and result.resolved is not None
            and result.resolved_id is not None
            and (
                result.resolved_id in refused
                or fragment_of is not None
                or not station_matches(call.destination, result.resolved, result.resolved_id)
            )
        )
        if (
            blocked
            and fragment_of is None
            and result.resolved is not None
            and result.resolved_id is not None
            and not is_exonym_of(call.destination, result.resolved, result.resolved_id)
        ):
            refused.setdefault(result.resolved_id, (call.destination, result.resolved))
        span.set_attribute("umstieg.guard", "blocked" if blocked else "on" if guard else "off")
        records.append(
            CallRecord(call.destination, result.resolved, result.resolved_id, result.foreign, blocked, renamed)
        )
        span.set_attribute("umstieg.miss", result.miss)
        if result.resolved is not None and result.resolved_id is not None:
            span.set_attribute("umstieg.resolved", result.resolved)
            span.set_attribute("umstieg.resolved_id", result.resolved_id)
            span.set_attribute("umstieg.foreign", bool(result.foreign))
        if blocked and result.resolved is not None:
            first, shown = fragment_of or refused.get(result.resolved_id or "", (None, result.resolved))
            first = first if first != call.destination else None
            report_mismatch(call.destination, shown, model=model, question_id=question_id, first=first)
            return json.dumps({"error": mismatch_error(call.destination, shown, first)}, ensure_ascii=False)
        return json.dumps(result.payload, ensure_ascii=False)


class RunFailed(Exception):  # noqa: N818
    """A turn raised after earlier turns were billed: carries what was spent so callers can still count it."""

    def __init__(self, answer: Answer) -> None:
        super().__init__(str(answer))
        self.answer = answer


@contextmanager
def own_trace(conversation: str | None) -> Generator[None]:
    """Start a fresh trace so one run is one trace. Only resets the trace id: the caller makes the spans."""
    sentry_sdk.new_trace()
    if conversation:
        sentry_sdk.get_current_scope().set_conversation_id(conversation)
    try:
        yield
    finally:
        sentry_sdk.get_current_scope().remove_conversation_id()


def run(  # noqa: PLR0913
    provider: Provider,
    model: str,
    *,
    live: bool,
    max_usd: float,
    guard: bool = False,
    question_id: str = "",
    question: str = "",
) -> Answer:
    spent = 0.0
    records: list[CallRecord] = []
    refused: dict[str, tuple[str, str]] = {}
    text = ""
    conversation = (
        f"{question_id or 'ask'}-{'on' if guard else 'off'}-{model.rsplit('/', 1)[-1]}-{uuid.uuid4().hex[:8]}"
    )
    with (
        own_trace(conversation),
        sentry_sdk.start_span(
            name="invoke_agent umstieg",
            attributes={
                "sentry.op": OP.GEN_AI_INVOKE_AGENT,
                SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
                SPANDATA.GEN_AI_AGENT_NAME: "umstieg",
                SPANDATA.GEN_AI_REQUEST_MODEL: model,
            },
        ),
    ):
        for _ in range(MAX_TURNS):
            if spent > max_usd:
                return Answer(text, spent, "budget", tuple(records))
            try:
                turn = provider.turn()
            except Exception as error:
                raise RunFailed(Answer(text, spent, "error", tuple(records))) from error
            spent += turn.cost_usd
            text = turn.text
            if not turn.calls:
                return Answer(text, spent, None, tuple(records))
            provider.add_results(
                [
                    (
                        call,
                        _execute(
                            call,
                            live=live,
                            guard=guard,
                            model=model,
                            question_id=question_id,
                            question=question,
                            records=records,
                            refused=refused,
                        ),
                    )
                    for call in turn.calls
                ],
            )
    return Answer(text, spent, "turns", tuple(records))
