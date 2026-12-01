# Changelog

Versioning rules: see `AGENTS.md`, "Versioning and releases".

## v0.1.0 (2026-12-01)

The first tagged release, on `f2ac92d`. It is the code consumers had been installing from `main`.

- `run_claude(prompt, *, model=None, timeout=60, add_dirs=None) -> str`
- `run_claude_json(...) -> dict[str, Any]`
- Exceptions: `ClaudeError`, `ClaudeTimeoutError`, `JsonParseError`
