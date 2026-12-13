"""The station guard: refuses a connection whose resolved station is not the place the user asked for."""

import re
from dataclasses import dataclass

import sentry_sdk

from umstieg.search import SWISS_UIC_PREFIX, plain

# Real destinations abroad, the only asked names allowed to resolve outside Switzerland.
FOREIGN_DESTINATIONS = frozenset({"milano", "munchen"})


# Same place under another language's name: a refused id may be retried by the local name.
EXONYMS = {
    "geneva": "Genève",
    "genf": "Genève",
    "ginevra": "Genève",
    "milan": "Milano",
    "mailand": "Milano",
    "munich": "München",
    "monaco di baviera": "München",
}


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


def is_leading_part(asked: str, name: str) -> bool:
    """Report whether the name, punctuation folded, starts with the asked name as whole words."""
    want = _words(asked)
    return bool(want) and re.match(re.escape(want) + r"\b", _words(name)) is not None


def station_matches(asked: str, resolved: str, resolved_id: str) -> bool:
    """Match when the resolved name starts with the asked name as whole words."""
    if not is_leading_part(asked, resolved):
        return False
    return resolved_id.startswith(SWISS_UIC_PREFIX) or _words(asked).split()[0] in FOREIGN_DESTINATIONS


def local_name(asked: str, resolved: str, resolved_id: str) -> str | None:
    """Give the local name when the asked name is a known foreign-language name for the resolved station."""
    local = EXONYMS.get(_words(asked))
    return local if local is not None and station_matches(local, resolved, resolved_id) else None


def is_exonym_of(asked: str, resolved: str, resolved_id: str) -> bool:
    return local_name(asked, resolved, resolved_id) is not None


def is_renamed(question: str, asked: str) -> bool:
    """Report whether the asked name, folded, is missing from the question as whole words."""
    want = _words(asked)
    return not want or not re.search(rf"\b{re.escape(want)}\b", _words(question))


def mismatch_error(asked: str, resolved: str, first: str | None = None) -> str:
    """Name the first request on a repeat block, where the retry name is the refused station's own."""
    if first is None:
        return (
            f"The timetable matched '{asked}' to '{resolved}', a different place. Retry with the station's local name."
        )
    return (
        f"'{resolved}' is the station the timetable picked for '{first}', and it is a different place. "
        f"Retry with the local name of '{first}'."
    )


def report_mismatch(asked: str, resolved: str, *, model: str, question_id: str, first: str | None = None) -> None:
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = ["station-mismatch", plain(first or asked)]
        scope.set_tag("model", model)
        scope.set_tag("question", question_id)
        message = f"Station mismatch: {asked} resolved to {resolved}"
        if first is not None:
            message = f"Station mismatch: {first} resolved to {resolved} (retried as {asked})"
        sentry_sdk.capture_message(message, level="warning")
