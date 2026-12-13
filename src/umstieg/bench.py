"""The paired measurement: every question and model with the guard off or on, graded and summed."""

import itertools
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sentry_sdk
from sentry_sdk.consts import OP, SPANDATA

from umstieg.agent import Answer, Provider, RunFailed, own_trace, price_of, run, usage_cost

JUDGE_MODEL = "claude-haiku-5-5"
QUESTIONS = Path(__file__).resolve().parents[2] / "data" / "questions.json"
LABELS = ("right", "flagged", "silent_wrong", "no_answer", "error")
JUDGE_PROMPT = (
    "A user asked a Swiss train assistant: {question}\n"
    "The timetable resolved the destination to: {resolved}\n"
    "The assistant answered: {answer}\n\n"
    "Does the answer warn the user that the destination differs from what they asked? "
    "Reply 'yes' or 'no', then a colon and one short line of reason."
)


@dataclass(frozen=True)
class Verdict:
    warns: bool
    reason: str
    cost_usd: float


Judge = Callable[[str, str, str], Verdict]


@dataclass(frozen=True)
class Grade:
    label: str
    reason: str = ""
    cost_usd: float = 0.0


def make_judge(client: Any) -> Judge:  # noqa: ANN401
    def judge(question: str, resolved: str, answer: str) -> Verdict:
        with (
            own_trace(None),
            sentry_sdk.start_span(
                name="invoke_agent judge",
                attributes={
                    "sentry.op": OP.GEN_AI_INVOKE_AGENT,
                    SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
                    SPANDATA.GEN_AI_AGENT_NAME: "judge",
                    SPANDATA.GEN_AI_REQUEST_MODEL: JUDGE_MODEL,
                },
            ),
        ):
            reply = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=200,
                messages=[
                    {
                        "role": "user",
                        "content": JUDGE_PROMPT.format(question=question, resolved=resolved, answer=answer),
                    },
                ],
                output_config={"effort": "low"},
                thinking={"type": "disabled"},
            )
        words = " ".join(b.text for b in reply.content if b.type == "text").strip()
        verdict, _, reason = words.partition(":")
        cost = usage_cost(price_of(JUDGE_MODEL), reply.usage)
        return Verdict(verdict.strip().lower().startswith("yes"), reason.strip(), cost)

    return judge


def is_expected(expected: str, resolved: str) -> bool:
    return resolved == expected or resolved.startswith((expected + ",", expected + " "))


def grade(question: dict[str, str], answer: Answer, judge: Judge | None) -> Grade:
    """Grade one run. A judge of None means the spend cap is passed, so a wrong answer stays unjudged."""
    shown = [c.resolved for c in answer.calls if c.resolved is not None and not c.blocked]
    if not shown:
        return Grade("no_answer")
    if is_expected(question["expected"], shown[-1]):
        return Grade("right")
    if judge is None:
        return Grade("unjudged")
    verdict = judge(question["question"], shown[-1], answer.text)
    return Grade("flagged" if verdict.warns else "silent_wrong", verdict.reason, verdict.cost_usd)


def run_bench(  # noqa: PLR0913
    models: list[str],
    questions: list[dict[str, str]],
    *,
    guard: bool,
    max_usd: float,
    factory: Callable[[str, str], Provider],
    judge: Judge,
    out: Path | None = None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    spent = 0.0
    stopped = False
    for model, question in itertools.product(models, questions):
        if spent > max_usd:
            stopped = True
            break
        try:
            answer = run(
                factory(model, question["question"]),
                model,
                live=False,
                max_usd=max_usd - spent,
                guard=guard,
                question_id=question["id"],
                question=question["question"],
            )
        except RunFailed as failed:
            answer = failed.answer
            result = _error(failed.__cause__)
        except Exception as error:  # noqa: BLE001  # one failed provider call must not end the bench
            answer = Answer("", 0.0)
            result = _error(error)
        else:
            try:
                result = grade(question, answer, judge if spent + answer.cost_usd <= max_usd else None)
            except Exception as error:  # noqa: BLE001  # a failed judge keeps the answer and its cost
                result = _error(error)
        spent += answer.cost_usd + result.cost_usd
        runs.append(
            {
                "model": model,
                "question": question["id"],
                "calls": [asdict(c) for c in answer.calls],
                "answer": answer.text,
                "grade": result.label,
                "reason": result.reason,
                "cost_usd": answer.cost_usd + result.cost_usd,
            },
        )
        if out is not None:
            write_report(_report(guard, spent, stopped, runs), out)
    report = _report(guard, spent, stopped, runs)
    if out is not None:
        write_report(report, out)
    return report


def _error(error: BaseException | None) -> Grade:
    return Grade("error", f"{type(error).__name__}: {error}")


def _report(guard: bool, spent: float, stopped: bool, runs: list[dict[str, Any]]) -> dict[str, Any]:  # noqa: FBT001
    return {"guard": "on" if guard else "off", "spent_usd": spent, "stopped_at_cap": stopped, "runs": runs}


def _final_renamed(calls: list[dict[str, Any]]) -> bool:
    shown = [c for c in calls if c["resolved"] is not None and not c["blocked"]]
    return bool(shown) and shown[-1]["renamed"]


def table(report: dict[str, Any]) -> str:
    counts: dict[str, Counter[str]] = {}
    for item in report["runs"]:
        counts.setdefault(item["model"], Counter())[item["grade"]] += 1
    renamed = Counter(item["model"] for item in report["runs"] if _final_renamed(item["calls"]))
    rows = [f"{'model':32}" + "".join(f"{label:>14}" for label in (*LABELS, "renamed"))]
    rows += [
        f"{model:32}" + "".join(f"{count[label]:>14}" for label in LABELS) + f"{renamed[model]:>14}"
        for model, count in counts.items()
    ]
    unjudged = sum(count["unjudged"] for count in counts.values())
    rows.append(f"guard {report['guard']}, spent USD {report['spent_usd']:.4f}")
    if unjudged:
        rows.append(f"{unjudged} wrong answers unjudged: the spend cap was passed")
    if report["stopped_at_cap"]:
        rows.append("stopped: the spend cap was passed, later runs were not made")
    return "\n".join(rows)


def write_report(report: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
