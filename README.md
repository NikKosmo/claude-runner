# claude-runner

A small Python wrapper for `claude -p`, the Claude Code CLI in print mode. It runs the CLI in a clean subprocess and returns either the text or a parsed JSON object, so callers don't each re-solve the same problems.

## What it handles for you

- **Isolation.** It drops `CLAUDECODE` from the environment, so a call works from inside a Claude Code session. It passes `--setting-sources local` and runs in `~/.config/nohooks`, so your user hooks and settings don't fire.
- **Errors.** The CLI's failures surface as typed exceptions: a non-zero exit, a timeout, or a missing binary.
- **JSON.** It strips markdown fences and finds the JSON object even when the model adds text before or after it.

It has no runtime dependencies, just the standard library. It needs Python 3.11+ and the `claude` CLI on `PATH`.

## Install

Install from git, pinned to a release tag:

```bash
pip install "claude-runner @ git+https://github.com/NikKosmo/claude-runner.git@v0.1.0"
```

or put that line in `requirements.txt`.

**Do not `pip install claude-runner` from PyPI.** The package of that name on PyPI is unrelated. It has the same import name, `claude_runner`, but a different API and behaviour, and an unpinned requirement can resolve to it without any error.

## Use

```python
from claude_runner import ClaudeError, run_claude, run_claude_json

text = run_claude("Summarise this paragraph: ...", model="sonnet", timeout=90)

data = run_claude_json("Return JSON with keys shop, date, total for: ...")
# data is a dict; a reply without a JSON object raises JsonParseError
```

- `run_claude(prompt, *, model=None, timeout=60, add_dirs=None) -> str`
- `run_claude_json(prompt, *, model=None, timeout=60, add_dirs=None) -> dict[str, Any]`
- `add_dirs` grants the CLI read access to directories (`--add-dir`).

**Exceptions:** `ClaudeError` (non-zero exit, CLI not found, OS error); `ClaudeTimeoutError` and `JsonParseError` are both subclasses of it.

## Versions

Releases are git tags (`vX.Y.Z`). Before 1.0, a minor bump marks a change a caller can notice. See [CHANGELOG.md](CHANGELOG.md).

## Development

`quality-gate.yaml` lists the environment setup and every check a change must pass. CI runs the same checks.

## License

MIT. See [LICENSE](LICENSE).
