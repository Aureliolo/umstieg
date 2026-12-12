# Umstieg

A small Swiss train agent that shows how a silent wrong-station answer looks in Sentry Agent Tracing.

```
uv run umstieg ask "Nächster Zug nach Sitten?" --model claude-haiku-5-5
uv run umstieg ask "Next train to Lucerne?" --model vendor/model:free
uv run poe gate
```

Keys come from the environment (see `.env.example`). Answers replay `data/recordings` unless `--live` is given.
