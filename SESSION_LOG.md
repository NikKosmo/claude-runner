# Session Log

> Format: `common_rules/session_log.md`

- **2026-12-01 22:55** | `completed` | Public-repo hygiene (proposal §7).
  - **New files:**
    - `README.md`: what the package does, a git-only install pinned to a tag, a warning that the PyPI package of the same name is unrelated, the public API and exceptions, and version policy.
    - `LICENSE`: MIT, matching `pyproject.toml`.
  - **`AGENTS.md`:** the workspace note now says it applies only to the author's local setup, and the command lists point to `quality-gate.yaml`.
  - **`.gitignore`:** adds `.pytest_cache/`, `.coverage`, `.DS_Store` and `.env`.
  - Docs only; no code or check settings changed.
- **2026-12-01 22:53** | `completed` | Quality-gate bootstrap, in one hand-made commit (proposal §2.0).
  - **Tools:** exact pins matching delivery-boy (ruff 0.17.5, pyright 1.1.414, pytest 8.3.4, pytest-cov 7.0.0, vulture 2.16, jscpd 5.4.3).
  - **Type checking:** pyright is strict on `src/` and standard on tests and scripts. The two strict errors in `_parse_json` are fixed with a typed `_as_object` helper. The fallback loop no longer re-checks `isinstance` after `raw_decode` at `{`, because a JSON value starting at `{` is always an object; behaviour is unchanged.
  - **Ruff:** adds C901, PLR0911/0912/0913/0915, ARG (tests and scripts exempt), PT, ANN, DTZ, BLE and PGH003/004. `pytest.raises` now requires `match=` for the three exceptions.
  - **Tests:** 6 `match=` added and 37 `-> None` annotations. Two tests for `_ensure_nohooks_dir` bring branch coverage to 100 percent, which is now the gate's threshold.
  - **New files:** `quality-gate.yaml` (setup, 8 checks, watch list), `scripts/check_test_asserts.py` (copied from delivery-boy), `CHANGELOG.md`, and a "Versioning and releases" section in `AGENTS.md`.
  - **CI:** runs on push to main and on PRs, with the same checks as the gate. `lint` runs on 3.11, with pyright run without a path. `test` runs the suite on 3.11 and then on 3.12 inside one job. The jobs are deliberately not a matrix: a matrix renames the checks to `lint (3.11)` and so on, and the PRs then wait forever on the `lint`/`test` checks `main` requires.
  - **Result:** delivery-boy can now build cards for this repo.
- **2026-12-01 16:40** | `completed` | Tagged `f2ac92d` as annotated `v0.1.0` and pushed it. It is the commit loom, german and english already ran from `@main`. Those three now pin `@v0.1.0` (loom #92, german-learning #43, english-learning #14), and delivery-boy dropped the unused dependency (#121). A fresh install of the pinned line resolves to `f2ac92d`.
