"""Command line: umstieg ask "<question>" --model <id> [--guard off], umstieg bench, or umstieg locate <place>."""

import argparse
import json
import os
from pathlib import Path

import sentry_sdk

from umstieg.guard import local_name, station_matches
from umstieg.search import recorded_places, recording_path, search_connections

ORIGIN = "Zürich HB"
MODEL_HELP = "claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5, or an OpenRouter id ending :free"
KEY_FILE_HINT = "in .env and run with --env-file .env"


def locate(destination: str, *, live: bool) -> str:
    result = search_connections(ORIGIN, destination, live=live)
    if result.resolved is None or result.resolved_id is None:
        if recording_path(destination).exists():
            msg = f"The recording for {destination} holds no connection from {ORIGIN}. Try --live."
        else:
            msg = (
                f"No recording for {destination}. Try --live. Recorded places include {', '.join(recorded_places(5))}."
            )
        raise SystemExit(msg)
    if station_matches(destination, result.resolved, result.resolved_id):
        verdict = "passed"
    elif local := local_name(destination, result.resolved, result.resolved_id):
        verdict = f"blocked, a retry as {local} would pass"
    else:
        verdict = "blocked"
    return f"{ORIGIN} to {destination}: the timetable picks {result.resolved} ({result.resolved_id}), guard {verdict}"


def require_keys(models: list[str], *, judge: bool) -> None:
    """Exit with the name of the missing key before any call is made."""
    needed: set[str] = {"ANTHROPIC_API_KEY"} if judge else set()
    for model in models:
        if model.startswith("claude-"):
            needed.add("ANTHROPIC_API_KEY")
        elif model.endswith(":free"):
            needed.add("OPENROUTER_API_KEY")
        else:
            msg = f"Unknown model {model}. Use {MODEL_HELP}."
            raise SystemExit(msg)
    missing = sorted(key for key in needed if not os.environ.get(key))
    if missing:
        msg = f"Set {' and '.join(missing)} {KEY_FILE_HINT}."
        raise SystemExit(msg)


def main() -> None:
    parser = argparse.ArgumentParser(prog="umstieg")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--model", required=True, help=MODEL_HELP)
    ask.add_argument(
        "--guard", choices=["off", "on"], default="on", help="block a station that is not the place asked for"
    )
    ask.add_argument("--live", action="store_true", help="call the timetable API instead of the recordings")
    ask.add_argument("--max-usd", type=float, default=0.05, help="stop asking the model once this much is spent")
    bench = commands.add_parser("bench", help="run every question per model, graded")
    bench.add_argument("--models", required=True, help="comma separated model ids, as for ask --model")
    bench.add_argument(
        "--guard", choices=["off", "on"], required=True, help="block a station that is not the place asked for"
    )
    bench.add_argument("--out", type=Path, required=True, help="results file to write")
    bench.add_argument("--max-usd", type=float, default=0.50, help="stop the bench once this much is spent")
    where = commands.add_parser("locate", help="show which station the timetable picks, no key needed")
    where.add_argument("destination")
    where.add_argument("--live", action="store_true", help="call the timetable API instead of the recordings")
    args = parser.parse_args()
    if args.command == "locate":
        print(locate(args.destination, live=args.live))  # noqa: T201
        return

    # Imported here because anthropic and openai take seconds to load and locate needs neither.
    import anthropic  # noqa: PLC0415

    from umstieg.agent import RunFailed, make_provider, run  # noqa: PLC0415
    from umstieg.bench import QUESTIONS, make_judge, run_bench, table  # noqa: PLC0415

    require_keys(args.models.split(",") if args.command == "bench" else [args.model], judge=args.command == "bench")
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
        if all(item["grade"] == "error" for item in report["runs"]):
            msg = "Every run failed."
            raise SystemExit(msg)
        return
    try:
        answer = run(
            make_provider(args.model, args.question),
            args.model,
            live=args.live,
            max_usd=args.max_usd,
            guard=args.guard == "on",
            question=args.question,
        )
    except RunFailed as failed:
        msg = f"The model call failed: {failed.__cause__}"
        raise SystemExit(msg) from failed
    print(answer.text)  # noqa: T201
    if answer.stopped:
        print(f"[stopped: {answer.stopped}, spent USD {answer.cost_usd:.4f}]")  # noqa: T201
    sentry_sdk.flush()
