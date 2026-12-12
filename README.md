# Umstieg

Umstieg is a small Swiss train agent that shows how a silent wrong-station answer looks in Sentry Agent Tracing. Ask the public timetable for a train to Lucerne and it answers with HTTP 200, but the station it picked is Lucens, a village in canton Vaud. Nothing fails, so nothing alerts. The guard in this repo compares the station the timetable picked with the place the user asked for and blocks a mismatch.

## Try it without keys

```
uv sync
uv run umstieg locate Lucerne
```

```
Zürich HB to Lucerne: the timetable picks Lucens (8504121), guard blocked
```

`uv run umstieg locate Luzern` gives `Zürich HB to Luzern: the timetable picks Luzern (8505000), guard passed`. It reads `data/recordings`, makes no model call and needs no key. Add `--live` to ask the timetable API instead.

## Run the agent

Copy `.env.example` to `.env`, fill in the three keys and pass the file with `--env-file .env`. Nothing else loads it.

- `ANTHROPIC_API_KEY` runs `claude-` models and the judge that grades answers in the bench.
- `OPENROUTER_API_KEY` runs the OpenRouter models whose ids end in `:free`.
- `SENTRY_DSN` sends the traces to your Sentry project. Without it the agent runs untraced.

```
uv run --env-file .env umstieg ask "Next train to Lucerne?" --model claude-haiku-5-5
uv run --env-file .env umstieg bench --models claude-haiku-5-5,liquid/lfm-3-1.7b:free --guard on --out results/guard-on.json
```

Answers replay `data/recordings` (recorded 12 Dec 2026, before the timetable change of 13 Dec) unless `--live` is given.

## What Sentry sees

One run is one trace and one Sentry conversation. The judge runs in its own trace. The trace has an `invoke_agent` span, a `chat` span per model turn and an `execute_tool` span per timetable call. The `execute_tool` span carries these attributes.

- `umstieg.asked`: the destination the model sent to the timetable.
- `umstieg.resolved`: the station name the timetable picked.
- `umstieg.resolved_id`: the id of that station.
- `umstieg.foreign`: true when the id is not a Swiss one (it does not start with 85).
- `umstieg.renamed`: true when the model asked for a name that is not in the user's question.
- `umstieg.guard`: `off` when the guard is disabled, `on` when it let the call through, `blocked` when it refused the answer.

## Results

`results/` holds the bench results files. They will be added later.

## Gate

```
uv run poe gate
```
