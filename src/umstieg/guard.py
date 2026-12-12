"""The station guard: refuses a connection whose resolved station is not the place the user asked for."""

import re
from dataclasses import dataclass

import sentry_sdk

from umstieg.search import SWISS_UIC_PREFIX, plain

# Real destinations abroad, the only asked names allowed to resolve outside Switzerland.
FOREIGN_DESTINATIONS = frozenset({"milano", "munchen"})


@dataclass(frozen=True)
class CallRecord:
    asked: str
    resolved: str | None
    resolved_id: str | None
    foreign: bool | None
    blocked: bool


def station_matches(asked: str, resolved: str, resolved_id: str) -> bool:
    """Match when the name before the first comma is the asked name or starts with it as a word."""
    want = plain(asked)
    head = plain(resolved.split(",", 1)[0])
    if not want or not re.match(re.escape(want) + r"\b", head):
        return False
    return resolved_id.startswith(SWISS_UIC_PREFIX) or want in FOREIGN_DESTINATIONS


def mismatch_error(asked: str, resolved: str) -> str:
    return f"The timetable matched '{asked}' to '{resolved}', a different place. Retry with the station's local name."


def report_mismatch(asked: str, resolved: str, *, model: str, question_id: str) -> None:
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = ["station-mismatch", plain(asked)]
        scope.set_tag("model", model)
        scope.set_tag("question", question_id)
        sentry_sdk.capture_message(f"Station mismatch: {asked} resolved to {resolved}", level="warning")
