"""The station guard: refuses a connection whose resolved station is not the place the user asked for."""

import re
from dataclasses import dataclass

import sentry_sdk

from umstieg.search import SWISS_UIC_PREFIX, plain

# Real destinations abroad, the only asked names allowed to resolve outside Switzerland.
FOREIGN_DESTINATIONS = frozenset({"milano", "munchen"})


def _words(name: str) -> str:
    return re.sub(r"[^\w]+", " ", plain(name)).strip()


@dataclass(frozen=True)
class CallRecord:
    asked: str
    resolved: str | None
    resolved_id: str | None
    foreign: bool | None
    blocked: bool
    renamed: bool = False


def station_matches(asked: str, resolved: str, resolved_id: str) -> bool:
    """Match when the resolved name, punctuation folded, starts with the asked name as whole words."""
    want = _words(asked)
    if not want or not re.match(re.escape(want) + r"\b", _words(resolved)):
        return False
    return resolved_id.startswith(SWISS_UIC_PREFIX) or want.split()[0] in FOREIGN_DESTINATIONS


def names_the_place(asked: str, resolved: str) -> bool:
    """Report whether the asked name appears as whole words inside the resolved name, as in Sitten and Turgi, Sitten."""
    want = _words(asked)
    return bool(want) and re.search(rf"\b{re.escape(want)}\b", _words(resolved)) is not None


def is_renamed(question: str, asked: str) -> bool:
    """Report whether the asked name, folded, is missing from the question as whole words."""
    want = _words(asked)
    return not want or not re.search(rf"\b{re.escape(want)}\b", _words(question))


def mismatch_error(asked: str, resolved: str) -> str:
    return f"The timetable matched '{asked}' to '{resolved}', a different place. Retry with the station's local name."


def report_mismatch(asked: str, resolved: str, *, model: str, question_id: str) -> None:
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = ["station-mismatch", plain(asked)]
        scope.set_tag("model", model)
        scope.set_tag("question", question_id)
        sentry_sdk.capture_message(f"Station mismatch: {asked} resolved to {resolved}", level="warning")
