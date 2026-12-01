# claude-runner — Technical Guide

**Multi-project workspace (author's local setup only):** in the author's checkout this repo sits inside a larger private workspace. If `../AGENTS.md` exists, **you MUST read it before proceeding**: it holds cross-project standards and shared rules (`common_rules/`). In a plain clone, that file doesn't exist, and this note doesn't apply.

## Purpose

Clean subprocess wrapper for `claude -p` CLI invocations. Handles env isolation, hooks bypass, markdown fence stripping, and JSON extraction so callers don't have to.

## Quick Commands

`quality-gate.yaml` is the source of truth. Its `setup` builds `.venv`, and its `checks` list every command a change must pass. CI runs the same checks. The most common ones:

```bash
.venv/bin/python -m pytest -q --tb=short --cov   # tests, 100% branch coverage
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pyright                      # strict on src/, standard elsewhere
```

## Public API

```python
from claude_runner import run_claude, run_claude_json

# Raw text response
text = run_claude("summarize this", model="claude-sonnet-4-6", timeout=90)

# Parsed JSON response
data = run_claude_json("extract as JSON: {shop, date, total}", timeout=60)
```

**Exceptions:** `ClaudeError`, `ClaudeTimeoutError`, `JsonParseError`

## Versioning and releases

Consumers install from git and pin a tag: `claude-runner @ git+https://github.com/NikKosmo/claude-runner.git@vX.Y.Z`. Never publish to PyPI: `claude-runner` there is an unrelated package with the same import name.

While the version is 0.x:

- **Minor bump** (0.1 → 0.2) for anything a consumer can notice. That includes a removed or renamed public name, a changed signature or default (such as `timeout=60`), a changed exception type or message format, and a changed `claude` CLI invocation.
- **Patch bump** for fixes that keep behaviour, and for docs or tests.
- **1.0.0** once the public API has stood still through one consumer cycle.

**Release procedure:** a PR bumps `version` in `pyproject.toml` and adds a `CHANGELOG.md` entry. After it merges, tag `vX.Y.Z` (annotated) on the merge commit. Never move or delete a tag.

**Consumers** (loom, german, english) bump only for a minor release or for a fix they need. A patch tag needs no consumer PR.

## Architecture

Single module: `src/claude_runner/runner.py`

- `run_claude()` → `subprocess.run` with env/cwd isolation → raw text
- `run_claude_json()` → `run_claude()` → fence strip → `json.JSONDecoder.raw_decode` → dict
- Env isolation: strips `CLAUDECODE`, uses `--setting-sources local`, cwd `~/.config/nohooks`
- Zero runtime dependencies (stdlib only)

## Test Commands

Run every check in `quality-gate.yaml`, in order.
