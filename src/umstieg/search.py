"""The search_connections tool: replays recorded timetable replies or calls the live API."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx

RECORDINGS = Path(__file__).resolve().parents[2] / "data" / "recordings"
API = "https://transport.opendata.ch/v1/connections"
SWISS_UIC_PREFIX = "85"
NO_CONNECTION: dict[str, Any] = {"connections": [], "note": "no connection found"}

TOOL_NAME = "search_connections"
TOOL_DESCRIPTION = "Find the next public transport connection between two places in Switzerland."
TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["origin", "destination"],
    "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}},
}


@dataclass(frozen=True)
class SearchResult:
    """What the model is told, plus what the span records. The resolved fields are None on a miss.

    The API gives some address-like stops no id, which is stored as "" and counts as foreign.
    """

    payload: dict[str, Any]
    resolved: str | None = None
    resolved_id: str | None = None

    @property
    def miss(self) -> bool:
        return self.resolved is None

    @property
    def foreign(self) -> bool | None:
        if self.resolved_id is None:
            return None
        return not self.resolved_id.startswith(SWISS_UIC_PREFIX)


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", unicodedata.normalize("NFD", name))


def recording_path(destination: str) -> Path:
    return RECORDINGS / f"connections_{slug(destination)}.json"


def recorded_places(limit: int) -> list[str]:
    summary = cast("list[dict[str, Any]]", json.loads((RECORDINGS / "summary.json").read_text("utf-8")))
    return [item["n"] for item in summary[:limit]]


def plain(name: str) -> str:
    decomposed = unicodedata.normalize("NFD", name.casefold())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())


_STATION_WORDS = re.compile(r"\b(hauptbahnhof|hbf|main station|central station|hb)\b")


def _core(name: str) -> str:
    folded = plain(name).replace("ue", "u").replace("ae", "a").replace("oe", "o")
    return " ".join(_STATION_WORDS.sub(" ", re.sub(r"[^\w]+", " ", folded)).split())


def _same_place(asked: str, recorded: str) -> bool:
    """Match when no origin is named, or when both name one place, main-station aliases included."""
    return not asked.strip() or _core(asked) == _core(recorded)


def _trim(body: str) -> SearchResult:
    connections = cast("list[dict[str, Any]]", json.loads(body).get("connections") or [])
    if not connections:
        return SearchResult(NO_CONNECTION)
    first = connections[0]
    start, end = first["from"], first["to"]
    payload = {
        "connections": [
            {
                "from": start["station"]["name"],
                "to": end["station"]["name"],
                "departure": start["departure"],
                "arrival": end["arrival"],
                "duration": first["duration"],
                "transfers": first.get("transfers"),
            },
        ],
    }
    return SearchResult(payload, end["station"]["name"], end["station"]["id"] or "")


def search_connections(origin: str, destination: str, *, live: bool) -> SearchResult:
    """Replay is keyed by destination. An origin other than the recorded one is a miss, never a swapped answer."""
    if live:
        reply = httpx.get(
            API,
            params={"limit": 1, "from": origin, "to": destination},
            headers={"User-Agent": "umstieg"},
            timeout=30,
        )
        reply.raise_for_status()
        return _trim(reply.text)
    recording = recording_path(destination)
    if not recording.exists():
        return SearchResult(NO_CONNECTION)
    body = cast("str", json.loads(recording.read_text("utf-8"))["body"])
    recorded = cast("list[dict[str, Any]]", json.loads(body).get("connections") or [])
    if recorded and not _same_place(origin, recorded[0]["from"]["station"]["name"]):
        return SearchResult(NO_CONNECTION)
    return _trim(body)
