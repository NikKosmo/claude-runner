# TODO

Format: `common_rules/todo.md`. The code-quality items come from `docs/code_quality_proposal.md` (2026-11-30). Each one is explained in the proposal section it names.

## Active

## Backlog

- [P2] [ ] Add README.md with git-only install, PyPI name warning, public API and version policy (proposal §7) `2026-11-30` #docs
- [P2] [ ] Add an MIT LICENSE file matching pyproject.toml (proposal §7) `2026-11-30` #docs
- [P2] [ ] Fix AGENTS.md workspace note and point its commands to quality-gate.yaml (proposal §7) `2026-11-30` #docs
- [P2] [ ] Add .DS_Store, .env and .coverage to .gitignore (proposal §7) `2026-11-30` #hygiene
- [P2] [ ] Send the prompt to claude -p on stdin and release 0.2.0 (proposal R1) `2026-11-30` #fix
  - Done when the prompt is never in argv, `input=` is always set, and a real `claude -p` smoke test passes.
- [P2] [ ] Put at most the last 500 characters of stderr in the ClaudeError message and keep all of it on exc.stderr (proposal R4) `2026-11-30` #fix
  - Ship it in 0.2.0, as the first option (a) step.

## Blocked

- [P3] [✗] Write the option (a) scope rule and behaviour contract into AGENTS.md (proposal §5) `2026-11-30` #docs #blocked
  - Blocked until Nik decides option (a): shared plumbing in claude-runner.
- [P3] [✗] Make JSON object and array parsing public, after the stderr tail (proposal §5) `2026-11-30` #feature #blocked
  - Blocked until Nik decides option (a).

## Someday/Maybe
