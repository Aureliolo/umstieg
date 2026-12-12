"""Command line: umstieg ask "<question>" --model <id> [--live], umstieg bench, or umstieg locate <place>."""

import argparse
import json
import os
from pathlib import Path

import anthropic
import sentry_sdk

from umstieg.agent import make_provider, run
from umstieg.bench import QUESTIONS, make_judge, run_bench, table
from umstieg.guard import station_matches
from umstieg.search import search_connections

ORIGIN = "Zürich HB"


def locate(destination: str, *, live: bool) -> str:
    result = search_connections(ORIGIN, destination, live=live)
    if result.resolved is None or result.resolved_id is None:
        msg = f"No recording for {destination}. Try --live."
        raise SystemExit(msg)
    verdict = "passed" if station_matches(destination, result.resolved, result.resolved_id) else "blocked"
    return f"{ORIGIN} to {destination}: the timetable picks {result.resolved} ({result.resolved_id}), guard {verdict}"


def main() -> None:
    parser = argparse.ArgumentParser(prog="umstieg")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--model", required=True)
    ask.add_argument("--live", action="store_true", help="call the timetable API instead of the recordings")
    ask.add_argument("--max-usd", type=float, default=0.05)
    bench = commands.add_parser("bench", help="run every question per model, graded")
    bench.add_argument("--models", required=True, help="comma separated model ids")
    bench.add_argument("--guard", choices=["off", "on"], required=True)
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--max-usd", type=float, default=0.50)
    where = commands.add_parser("locate", help="show which station the timetable picks, no key needed")
    where.add_argument("destination")
    where.add_argument("--live", action="store_true", help="call the timetable API instead of the recordings")
    args = parser.parse_args()
    if args.command == "locate":
        print(locate(args.destination, live=args.live))  # noqa: T201
        return

    dsn = os.environ.get("SENTRY_DSN")
    if dsn:
        sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0)
    if args.command == "bench":
        report = run_bench(
            args.models.split(","),
            json.loads(QUESTIONS.read_text("utf-8")),
            guard=args.guard == "on",
            max_usd=args.max_usd,
            factory=make_provider,
            judge=make_judge(anthropic.Anthropic()),
            out=args.out,
        )
        print(table(report))  # noqa: T201
        sentry_sdk.flush()
        return
    answer = run(
        make_provider(args.model, args.question),
        args.model,
        live=args.live,
        max_usd=args.max_usd,
        question=args.question,
    )
    print(answer.text)  # noqa: T201
    if answer.stopped:
        print(f"[stopped: {answer.stopped}, spent USD {answer.cost_usd:.4f}]")  # noqa: T201
    sentry_sdk.flush()
