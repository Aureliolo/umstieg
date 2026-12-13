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

Copy `.env.example` to `.env`, fill in the keys for the models you want and pass the file with `--env-file .env`. Nothing else loads it.

- `ANTHROPIC_API_KEY` runs `claude-` models and the judge that grades answers in the bench.
- `OPENROUTER_API_KEY` runs the OpenRouter models whose ids end in `:free`.
- `SENTRY_DSN` sends the traces to your Sentry project. It is optional. Without it the agent runs untraced.

```
uv run --env-file .env umstieg ask "Next train to Lucerne?" --model claude-haiku-5-5 --guard on
uv run --env-file .env umstieg bench --models claude-haiku-5-5,liquid/lfm-3-1.7b:free --guard on --out results/guard-on.json
```

`--guard` is `on` by default for `ask`. Use `--guard off` to see the silent wrong answer. A key that is missing is named before any call is made.

Answers replay `data/recordings` unless `--live` is given. They were recorded just after midnight on 12 Dec 2026, before the timetable change of 13 Dec, so some trips are slow night connections. That is the timetable, not a model error.

The bench asks the 18 questions in `data/questions.json`. They are in German, French and Italian and use names the timetable does not know, such as Sitten for Sion, Soleure for Solothurn and Briga for Brig. Those names are where the wrong station shows up.

The guard blocks a foreign-language name. When the timetable sends it to a wrong station (Sitten, Soleure, Briga), the retry by the local name (Sion, Solothurn, Brig) passes. When the timetable sends it to the right station, the retry passes only for the names the guard lists, such as Geneva and Milan (Genève, Milano). For any other such name, such as Bienne, the retry by the local name stays blocked too, so the run ends without an answer. `locate Geneva` shows the listed case.

## What Sentry sees

One run is one trace and one Sentry conversation. The judge runs in its own trace. The trace has an `invoke_agent` span, a `chat` span per model turn and an `execute_tool` span per timetable call. The `execute_tool` span carries these attributes.

- `umstieg.asked`: the destination the model sent to the timetable.
- `umstieg.resolved`: the station name the timetable picked.
- `umstieg.resolved_id`: the id of that station.
- `umstieg.foreign`: true when the id is not a Swiss one (it does not start with 85).
- `umstieg.renamed`: true when the model asked for a name that is not in the user's question.
- `umstieg.miss`: true when the timetable returned no connection.
- `umstieg.guard`: `off` when the guard is disabled, `on` when it let the call through, `blocked` when it refused the answer.

A blocked call also raises a Sentry issue titled "Station mismatch: <asked> resolved to <station>". Issues are grouped per requested place and carry the `model` and `question` tags.

## Where the tracing lives

- `src/umstieg/agent.py`: `run` makes the `invoke_agent` span and gives each run its own trace and conversation id. `_execute` makes the `execute_tool` span and sets the `umstieg.*` attributes.
- `src/umstieg/guard.py`: `report_mismatch` raises the Sentry issue for a blocked call.
- `src/umstieg/bench.py`: the judge that grades answers runs in its own trace.
- The `chat` spans come from Sentry's own Anthropic and OpenAI integrations, which switch on by themselves. This repo does not make them.

In Sentry, open these pages.

- Explore, Traces: filter spans on `umstieg.resolved` (or `umstieg.asked` and `umstieg.guard`) to see every place the timetable mixed up.
- Issues: search for `Station mismatch`.
- Agents: one conversation per run, with its spans.

![A trace in Sentry with the blocked execute_tool span and its umstieg attributes](docs/trace.png)

## Results

Each model answered the same 18 questions. A right answer names the station the user meant. Wrong town counts every answer that named another station, whether or not the model warned about it. Runs that errored are left out of the three columns. Muse Ember had one such run with the guard off.

| Model | Off: right | Off: no answer | Off: wrong town | On: right | On: no answer | On: wrong town |
| --- | --- | --- | --- | --- | --- | --- |
| LFM 3 1.7B | 3 | 0 | 15 | 9 | 8 | 1 |
| Nemotron 3 Nano Omni 30B | 1 | 1 | 16 | 8 | 10 | 0 |
| Nemotron 3.5 Lightning | 11 | 0 | 7 | 16 | 2 | 0 |
| Muse Ember 1.1 | 8 | 0 | 9 | 16 | 2 | 0 |

The guard-off numbers come from `r2-off.json`. The guard-on numbers come from `r5-on.json`, the final guard, except Muse Ember, which comes from `r3-on.json`.

The results files in `results/`:

- `claude-off.json`, `claude-on.json`: Sonnet and Opus, guard off and on. Both answered every question right.
- `haiku-off.json`, `haiku-on.json`: Haiku, guard off and on.
- `free-off.json`, `free-on.json`: the four free models, first run, guard off and on.
- `r2-off.json`, `r2-on.json`: Haiku and the four free models, second run, guard off and on.
- `r3-on.json`: third guard-on run. The free models other than Muse Ember errored in it.
- `r4-on.json`: guard-on rerun of three free models.
- `r5-on.json`: guard-on rerun of the same three after the fragment block. This is the final guard.

## Gate

The gate needs Node for the duplicate-code check.

```
uv run poe gate
```
