"""Command line: umstieg ask "<question>" --model <id> [--live] [--max-usd N]."""

import argparse
import os

import sentry_sdk

from umstieg.agent import make_provider, run


def main() -> None:
    parser = argparse.ArgumentParser(prog="umstieg")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--model", required=True)
    ask.add_argument("--live", action="store_true", help="call the timetable API instead of the recordings")
    ask.add_argument("--max-usd", type=float, default=0.05)
    args = parser.parse_args()

    dsn = os.environ.get("SENTRY_DSN")
    if dsn:
        sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0)
    answer = run(make_provider(args.model, args.question), args.model, live=args.live, max_usd=args.max_usd)
    print(answer.text)  # noqa: T201
    if answer.stopped:
        print(f"[stopped: {answer.stopped}, spent USD {answer.cost_usd:.4f}]")  # noqa: T201
    sentry_sdk.flush()
