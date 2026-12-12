"""README commands that need keys must load the env file."""

from pathlib import Path

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


def test_key_commands_load_the_env_file() -> None:
    lines = [ln for ln in README.splitlines() if ln.startswith("uv run") and (" ask " in ln or " bench " in ln)]
    assert lines
    assert all("--env-file .env" in ln for ln in lines)
