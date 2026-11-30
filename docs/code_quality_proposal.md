# claude-runner: code-quality proposal

Measured at commit `f2ac92dc1a2a7804b1571a490884c7fb797c86be` (`f2ac92d`, HEAD of `main`, clean tree, even with `origin/main`) on 2026-11-30.
Measured numbers are tagged **[M#]**; the commands are listed in § 9. Nothing was changed in any repo.

## Summary

- **The code is already clean.** Almost every check passes today. The full gate costs one small sweep (2 pyright-strict errors in `src/`, 6 test `match=` gaps, 37 test return annotations) and needs no baseline or allowlist.
- **Set the gate up by hand, once.** delivery-boy cannot run on this repo without `quality-gate.yaml`, and after that file exists, every settings edit raises a hard signal. So pins, strict mode, fixes, rule selection and the gate file go into one hand-made bootstrap commit. delivery-boy cards start after it.
- **The real risk is how it ships, not the code.** There are no tags, the version has stayed `0.1.0` through every change, and four repos install `@main`. The consumers' venvs already run two different commits. Tag `v0.1.0` today, then pin.
- **One behaviour fix is worth making early:** always send the prompt on stdin. Today `claude -p` inherits the caller's stdin, and the prompt sits in argv.
- **Option (a)** (making claude-runner the shared home for the `claude` plumbing in german, english and loom) **is a decision still to be made.** It needs a scope rule before any code moves, because the four fence strippers and two verdict parsers in those repos behave differently.
- **Public-repo gaps:** no README, no LICENSE file (although `pyproject.toml` says MIT), and AGENTS.md points readers to a private workspace.

## 1. The repo in numbers

| Fact | Value | Source |
|---|---|---|
| Source / test lines | 193 (`runner.py` 182, `__init__.py` 11) / 289 | [M14], `runner.py`+tests = 471 lines [M12] |
| Tests | 37 test functions, one file | [M19] |
| Commits, all time | 6; 4 touch `src/` (`f472b94`, `005a64d`, `7734526`, `f2ac92d`) | [M3] [M4] |
| Code commits, last 180 days | 2, and they cancel out: `7734526` added the Gatekeeper fix (+52/+62), `f2ac92d` reverted it (−52/−62) | [M5] [M4] |
| Tags | none | [M2] |
| `version` in pyproject | `0.1.0`, never bumped | `pyproject.toml:7`, [M4] (pyproject touched only by `f472b94`) |
| Check tools | `ruff>=0.14.0`, `pyright>=1.1.400` (floating); `pytest==8.3.4` | `requirements_test.txt:1-3` |
| pyright mode | `basic`; 0 errors with the repo's config (pyright 1.1.414) | `pyproject.toml:45`, [M13] |
| CI | lint + test + gitignore, **on `pull_request` only**, Python 3.11 only | `.github/workflows/*.yml` |

**Churn is not a reason to ratchet here.** Net code churn over 180 days is zero. So every check below is either clean already or a one-time sweep, and the gate starts with an empty allowlist.

## 2. The gate, check by check

Recommended target: no baselines and no allowlist entries. `src/` is pyright-strict, tests are pyright `standard`, and the one rule exemption is `ARG` on tests. Each block stands alone.

### 2.0 Order: one bootstrap commit, made by hand
- **Why by hand:** there is no `quality-gate.yaml`, and delivery-boy reads its checks from that file (`../delivery-boy/src/delivery_boy/sequence.py:58-60`), so no card can run here yet. Once the file exists, an edit to anything on its `watch:` list (tool settings, `requirements_test.txt`) is a hard `gate-config-changed` signal, even when the edit tightens a check.
- **What goes in the one commit:**
  1. Exact tool pins (§ 2.1).
  2. pyright strict on `src/`, with its errors fixed (§ 2.6, R2).
  3. The `match=` and `-> None` fixes (§ 2.4, § 2.7).
  4. The ruff rule selection (§ 2.3, § 2.4, § 2.7, § 2.10).
  5. The coverage test and the 100% threshold (§ 2.5, R3).
  6. `quality-gate.yaml` with `setup`, `checks` and `watch:`.
- Strict mode and its fixes go in together, so the fixes are verified against a check that is switched on.
- **After it:** delivery-boy cards can run on this repo.

### 2.1 Exact-pinned tools + `quality-gate.yaml`: **gate now**
- **Numbers:** ruff and pyright float (`requirements_test.txt:2-3`). There is no `quality-gate.yaml` (`git ls-files`).
- **Do:** pin to delivery-boy's set: `ruff==0.17.5`, `pyright==1.1.414`, `pytest==8.3.4`, `pytest-cov==7.0.0`, `vulture==2.16`, `jscpd==5.4.3` (`../delivery-boy/requirements_test.txt`). Add a `quality-gate.yaml` modelled on `../kassenbot/quality-gate.yaml`, with `setup` (venv on 3.11, then install both requirements files), `checks` and `watch:`. Watch at least the ruff, pyright, coverage and pytest tables in `pyproject.toml`, `requirements_test.txt`, and any check script.
- **CI:** it runs on 3.11 only, but all four consumer venvs are `python3.12` [M16]. Add 3.12 to a matrix, run CI on `push` to `main` as well as on PRs (see § 7), and run `pyright` with no path (see § 2.6).
- **Risk:** none; this changes no code.

### 2.2 Suppression allowlist: **gate now, as "zero suppressions"**
- **Numbers:** 0 `noqa`, 0 `type: ignore`, 0 `pyright:`, 0 `pragma: no cover` [M14].
- **Do:** no `suppressions.txt`. The check fails on any suppression marker in `src/` or `tests/`. A grep line in the gate is enough, though unlike kassenbot's tokenize-based script it also matches text inside strings. If a suppression is ever truly needed, adopt kassenbot's `check_suppressions.py` then.
- **Why not the script now:** it would be an allowlist with nothing in it, guarding about 190 lines.

### 2.3 Ruff complexity (C901, PLR0911/0912/0913/0915) and ARG: **gate now; ARG exempt on tests**
- **Numbers:** 0 in `src/`, 0 in `tests/` [M8] [M14]. The highest cognitive complexity is 10 (complexipy, `_parse_json`) [M14].
- **Do:** select these codes, and keep a `tests/**` per-file-ignore for `ARG`, as kassenbot and delivery-boy do. The complexity codes stay on for tests, since there is nothing to exempt (the two sibling repos exempt some of those on tests too).
- **Why exempt ARG:** it is 0 today only because every `@patch` mock happens to be used. The first test with an unused patched mock would fail `ARG002`. A delivery-boy coder could not add a `noqa` or an exemption, and adding one later is a watched-settings edit.

### 2.4 Test strength: PT rules, every test asserts: **sweep, then gate**
- **Numbers:** plain `PT`: 0 [M8]. With claude-runner's three exceptions added to `raises-extend-require-match-for`: **6 × PT011**, at `tests/test_runner.py:87, 93, 97, 114, 280, 288` [M9]. Two of these (87, 97) check the message afterwards through `exc_info`, so moving that check into `match=` is mechanical.
- **Every test asserts:** by reading, all 37 tests assert. The ones without a bare `assert` use `pytest.raises`, which delivery-boy's checker counts as an assertion (`../delivery-boy/scripts/check_test_asserts.py:51`). Copy that script; by reading, it would pass today.
- **Risk:** nil. This is test-only.

### 2.5 Coverage: **sweep, then gate at 100% branch coverage instead of diff-cover 90%**
- **Numbers:** **not measured**; pytest was never run for this proposal. By reading: `_ensure_nohooks_dir` (`src/claude_runner/runner.py:127-130`) is patched out in every `run_claude` test, so its body never runs. Everything else looks covered.
- **Why 100% total rather than diff-cover:** with 182 lines, "all of it" is simpler than "90% of what changed", and it needs no `origin/main` in the gate.
- **Do:** measure first (`pytest --cov=src --cov-branch`), add the missing test (R3, test-only), then set `--cov-fail-under=100`. If measuring shows larger gaps, revisit the threshold before gating.

### 2.6 pyright strict: **sweep, then gate: strict on `src/`, tests at `standard`**
- **Numbers:** strict over the whole repo gives **4 errors: 2 in `src/`, 2 in tests. Only 2 of the 4 are of the "unknown type" kind** [M14]. Strict was not re-run for this proposal, and the measurement does not say which 2 are which.
- **Likely `src/` sites (by reading, not confirmed):** the two `isinstance(result, dict)` returns in `_parse_json` (`src/claude_runner/runner.py:159-160`, `176-177`). Narrowing `Any` there gives `dict[Unknown, Unknown]`. R2 fixes both.
- **Do:** as kassenbot does: `strict = ["src"]` with `typeCheckingMode = "standard"` for the rest. Set `enableTypeIgnoreComments = false` and `reportUnnecessaryTypeIgnoreComment = "error"`. CI must run `pyright` with no path, because today it runs `pyright src/` (`.github/workflows/lint.yml:15`) and skips the tests that `include` lists.
- **Not measured:** how many errors the tests have at `standard` (today they are checked at `basic`).
- **Why not strict on tests:** the tests import the private `_parse_json` and `_strip_fences` (`tests/test_runner.py:18`), which strict reports as private usage (inferred, not re-run). With zero suppressions, that would force a choice nobody has made: make the helpers public, test only through `run_claude_json`, or loosen a rule. If you want strict tests anyway, make that choice first.

### 2.7 ANN on tests: **sweep, then gate**
- **Numbers:** 37 × ANN201 in tests (missing `-> None`), 0 in `src/` [M14]. ruff reports 37 unsafe autofixes [M10].
- **Do:** apply the fix and select `ANN`. It is cheap and keeps one annotation rule for the whole repo.

### 2.8 vulture at 60: **gate now, `src/` only**
- **Numbers:** `src/` 0; `tests/` 32, all of them `mock.return_value` / `mock.side_effect` assignments, which are false positives [M11].
- **Do:** `vulture src --min-confidence 60`, as kassenbot does.

### 2.9 jscpd, no exclusions: **gate now**
- **Numbers:** 0 Python clones across `src/` and `tests/` [M12]. A run from the repo root also finds 1 YAML clone between `lint.yml` and `test.yml`.
- **Do:** use exactly `jscpd src tests --format python --no-gitignore --exit-code`. Naming the folders matters: with `--no-gitignore`, a root-level run would also scan the `.venv/` inside the repo.
- **Why bother at this size:** it costs one gate line, and it matters as soon as option (a) brings in code that exists in near-copies elsewhere.

### 2.10 DTZ, BLE, PGH003/004: **gate now**
- **Numbers:** 0 / 0 / 0 [M8]. There is no datetime use at all.
- PLW1514 (missing `encoding=`): **skip** for now. It is preview-only in ruff 0.17.5, and `src/claude_runner/runner.py:61` already passes `encoding="utf-8"`.

### 2.11 1,000-line cap: **skip**
- **Numbers:** largest file 182 lines [M14]. Even a large option (a) move would not come near the cap. Revisit when any file passes 500.

### 2.12 import-linter: **skip now; one contract after option (a)**
- **Numbers:** one module, so no import graph to constrain. If (a) adds modules, add a `forbidden` contract: the text helpers (fences, JSON) must not import `subprocess` or `runner`, so they stay pure and cheap to test.

### 2.13 Not adopted
- **`S` (bandit):** skip. Its only `src/` hit is S603 on the one `subprocess.run`, which is the package's purpose. The rest is S101/S108 noise in tests [M10].
- **deptry:** skip. No runtime dependencies (`requirements.txt:1`), 0 issues [M14]. It belongs in delivery-boy, which lists claude-runner but never imports it.

## 3. Refactoring and fix targets (ranked)

R1 and R4 **change behaviour**. They are fixes, not refactors, and ship together as 0.2.0. R2 changes no behaviour. R3 changes only tests.

### R1. Fix: always send the prompt on stdin (`src/claude_runner/runner.py:31-77`, `104-120`)
- **Problem:** without `add_dirs`, the prompt is a positional argv element (`runner.py:119`) and `input=None`. No consumer passes `add_dirs`, so all of them take this path. As a result:
  1. **The child inherits the caller's stdin.** This is the strongest reason. loom calls `run_claude` from a long-running service via `asyncio.to_thread` (`../loom/src/loom/llm/claude_cli.py:27`). german found that `codex exec` blocks on an inherited, never-closing pipe under that service (`../german/flashcards/scripts/card_generator.py:282-288`). **Unverified** for `claude -p`, but stdin-always removes the question.
  2. The prompt shows up in `ps` for anyone on the machine, and very large prompts run into the OS argument-size limit.
  3. The whole prompt can reach logs, but **only when a consumer logs the chained traceback.** `ClaudeError`'s own message holds no command (`runner.py:68-71`), while the chained `CalledProcessError` / `TimeoutExpired` renders it. german and loom use `str(exc)`.
- **Churn:** low. One real change to `run_claude` in 8 months (`add_dirs`), plus a change that was reverted.
- **Fix:** always pass `input=prompt`. That code path already exists and is tested (`test_add_dirs`, `tests/test_runner.py:218-230`). `_build_command` then returns only `cmd`, and two tests flip (`test_basic_call` line 137, `test_no_add_dirs_prompt_is_positional`).
- **Accept when:** the prompt is never in argv, `input=` is always set, and one manual smoke test with a real `claude -p` passes before tagging.
- **Risk:** medium-low. Every consumer's CLI invocation changes, so release it as **0.2.0**.

### R2. Refactor: one typed narrowing helper for `_parse_json` (`src/claude_runner/runner.py:152-182`)
- **Metrics:** the highest complexity in the repo (complexipy 10) [M14], 31 lines, very stable (1 commit, `f472b94`) [M7]. It is the likely site of both `src/` strict errors (§ 2.6).
- **Fix:** add `_as_object(value: object) -> dict[str, Any] | None`, used by both the direct parse and the `raw_decode` loop. This removes the duplicated `isinstance` branches and the `Unknown` types. It is also a function option (a) could make public (§ 5). Goes in the bootstrap commit.
- **Risk:** low. 12 direct tests plus 3 through `run_claude_json`.

### R3. Test only: cover `_ensure_nohooks_dir` (`src/claude_runner/runner.py:127-130`)
- **Metrics:** probably the only uncovered lines (§ 2.5).
- **Do:** add one test that runs `monkeypatch.setattr(runner, "_NOHOOKS_DIR", tmp_path / "x")`, calls the function and asserts the directory exists. **No change to `src/`.** Goes in the bootstrap commit and unblocks the 100% coverage gate.
- **Risk:** nil.

### R4. Fix: bound the stderr in `ClaudeError` (`src/claude_runner/runner.py:70-71`)
- **Problem:** the message embeds all of stderr. german puts that message into `failed_words.txt` (`../german/flashcards/scripts/card_generator.py:518-530`, `1342-1345`). For its own subprocess calls, german already keeps only a tail.
- **Fix:** keep the full text on an attribute (`exc.stderr`) and put only a tail in the message. Do it with R1 in the same 0.2.0. It is useful on its own, and it is also the first option (a) step (§ 5), because every consumer gets it through `run_claude` without changing code.
- **Accept when:** the message carries at most the last 500 characters of stderr (german's limit), and `exc.stderr` holds all of it.
- **Risk:** low. It changes the message format. loom wraps the message (`../loom/src/loom/llm/claude_cli.py:34`). Whether german or english match on message text was not checked.

## 4. Releases and pinning

- **Today:** no tags [M2]; `version = "0.1.0"` for all 4 code states. Consumer venvs: loom, german and english are on `f2ac92d`, delivery-boy is on `005a64d` [M16]. Their source is equivalent (the only `src/` change in between was added and reverted, [M4]), but nothing in the version would tell you that.
- **Step 1, no code change:** annotated tag `v0.1.0` on `f2ac92d`, which matches the pyproject version.
- **Versioning rule (0.x):**
  - **Minor bump** (0.1 → 0.2) for anything a consumer can notice. That covers a removed or renamed public name; a changed signature, default (e.g. `timeout=60`), exception type or message format; and a changed CLI invocation (R1).
  - **Patch bump** for fixes that keep behaviour, and for docs and tests.
  - **1.0.0** once option (a)'s public API has stood still through one consumer cycle.
- **What it costs:** all three consumers that use the package need a hand-made PR for each bump (loom, german and english have no gate). So: **consumers bump only on a minor release or for a fix they need. Patch tags need no consumer PR.**
- **Release procedure:** a PR bumps `version` and adds a `CHANGELOG.md` entry. After merge, tag `vX.Y.Z` on the merge commit, and never move or delete a tag. Optional: a GitHub tag ruleset protecting `v*`.
- **Do not publish to PyPI.** `claude-runner` on PyPI is an unrelated package with the same import name (`../german/requirements.txt:13-14`, `../english/requirements.txt:10-11`). The README must say "install from git".
- **Pin form for consumers:** `claude-runner @ git+https://github.com/NikKosmo/claude-runner.git@v0.1.0`. A tag is readable and moves only if someone force-pushes it. If you want immutability, pin the full SHA with the tag in a comment.

## 5. Option (a): the decision and what it needs first

Option (a) makes claude-runner the shared home of the `claude` plumbing in german, english and loom. **It is not decided yet.**

**What consumers use today:** all three call only `run_claude(prompt, model=, timeout=)` (`../loom/src/loom/llm/claude_cli.py:28-32`, `../german/flashcards/scripts/card_generator.py:719`, `../english/flashcards/scripts/card_generator.py:638`). None uses `run_claude_json`, `add_dirs` or `JsonParseError`. loom parses with its own `parse_llm_json`; german uses `json.loads` plus jsonschema. So making the JSON helpers public would serve no consumer until one of them changes behaviour.

If the answer is yes, these come first, in order:

1. **Gate + `v0.1.0` tag + consumers pinned** (§ 2, § 4). Otherwise every move lands in the consumers unannounced.
2. **A written public API:** in AGENTS.md and README, "names in `__all__` are public, `_` names are private". Today the public names are `run_claude`, `run_claude_json` and three exceptions (`src/claude_runner/__init__.py:5-11`).
3. **A written behaviour contract**, learned from the `7734526` revert: the library changes no machine state except creating `~/.config/nohooks`. It does not change binaries, global config or the environment of the caller.
4. **A scope rule.** Recommendation:
   - **In:** a bounded stderr tail in errors (R4), fence stripping, JSON object parse and JSON **array** parse (loom's practice script expects an array). These concern reading `claude -p` output.
   - **Out:** atomic write (file I/O; loom already has `../loom/src/loom/utils/atomic_write.py:11`), verdict parsing (deck-specific schema), and generic `run_command` (it also drives `codex`, which is not this package's job).
5. **Reconcile semantics before moving.** The copies are not equal:
   - Fence strippers: claude-runner requires the closing fence on its own line (`src/claude_runner/runner.py:146`). german splits on the *last* ```` ``` ```` (`../german/flashcards/scripts/card_generator.py:303-308`). Two more copies exist (german's `generate_exam_deck.py:227`, `../english/flashcards/scripts/card_generator.py:295`).
   - loom's `parse_llm_json` (`../loom/src/loom/llm/base.py:56-70`) uses `find`/`rfind`, raises `RuntimeError`, and does not check for a dict.
   - `parse_verdict` returns `list[dict[str, str]]` in german (`card_generator.py:384`) but `list[str]` in english (`card_generator.py:343`).

   Each consumer switch is a behaviour change, so test it against real captured model outputs from that consumer.
6. **One function per release, one consumer PR per release.** The **first step is the stderr tail** (R4). The parse helpers, made public with R2's typing, come later.

## 6. Consumer upgrades

Rule: every consumer pins a tag. An upgrade is a deliberate PR that only bumps the pin, reinstalls and runs that repo's tests. Consumers bump only on a minor release or for a fix they need (§ 4). In a repo with a delivery-boy gate, a `requirements.txt` edit raises `gate-config-changed`, which forces a stated reason. Order: loom → german → english.

loom, german and english have no `quality-gate.yaml`, so their changes are manual edits.

- **loom** (`../loom/requirements.txt:9`; imports at `../loom/src/loom/llm/claude_cli.py:10`, `../loom/tests/unit/test_claude_cli.py:8`): pin `@v0.1.0`. **Separate defect:** `../loom/scripts/generate_practice.py:22` imports `run` from `claude_runner`, and the script calls `await run(..., timeout_minutes=10)` and `result.is_error`. This API is not in claude-runner (all 6 commits, [M3]), so the script fails at import. It is a leftover from the other `claude-runner` package: `../loom/TODO.md:88` records the switch from LucaDeLeo's `run() → RunResult` to `run_claude`. `claude_cli.py` was migrated; the script was not. Fix it or delete it, and track that in loom's TODO.
- **german** (`../german/requirements.txt:15`; imports in `card_generator.py:74` and `generate_exam_deck.py:58`, both behind `try/except ImportError`): pin `@v0.1.0`. Also change the reinstall hint at `../german/flashcards/scripts/card_generator.py:229-231`, which tells users to install `@main`, to `pip install -r requirements.txt`. Note: the optional import means a broken install silently falls back to the SDK path instead of failing.
- **english** (`../english/requirements.txt:12`; `card_generator.py:74`): pin `@v0.1.0`, and change the same `@main` hint at `../english/flashcards/scripts/card_generator.py:221-223`.
- **delivery-boy** (`../delivery-boy/requirements.txt:2`): **remove the dependency.** No import exists in its code (the only code-search hit is a quote in a research JSON) [M17], and its venv is on a different commit than the others [M16]. Also check the `claude_runner` mentions at `../delivery-boy/AGENTS.md:42`; they read as history, so reword them only where they could mislead. delivery-boy does have a gate; this small edit is still listed as manual.

## 7. Public-repo hygiene

- **No README.md.** A visitor sees only the file list plus AGENTS.md and CLAUDE.md. Add a short README with what it does, install from git (with the PyPI-name warning), the public API, the version policy and the behaviour contract.
- **No LICENSE file**, although `pyproject.toml:10` says `license = "MIT"`. GitHub shows no license, and readers have no license text. Add one.
- **AGENTS.md assumes a private workspace:** line 3 sends readers to `../AGENTS.md` and `common_rules/`. Keep the line, but mark it as applying only to the author's local workspace.
- **AGENTS.md contradicts itself and CI:** Quick Commands say `pyright src/`, Test Commands say `pyright src/claude_runner/`, and CI runs `pyright src/` while the config includes tests. Replace both with "run the checks in `quality-gate.yaml`".
- **Commit messages:** 2 commits (`7734526`, `f2ac92d`) carry session links, and one includes a personal detail [M18]. **Do not rewrite history:** consumer venvs record `f2ac92d` [M16], and a rewrite breaks every SHA pin. Instead, leave session trailers out of public repos from now on.
- **Author email** in `pyproject.toml:12` is a personal address and is published. Keep it if that is intended; GitHub's noreply address is the alternative.
- **`.gitignore`** lacks `.DS_Store`, `.env`, `.coverage`. The gitignore workflow warns on `.DS_Store` and `.env` (`.github/workflows/check-gitignore.yml:48-56`) but nothing ignores them.
- **CI runs only on `pull_request`.** History is linear with no merge commits [M3], so a direct push to `main` would run no checks before consumers could install it. Add `push: branches: [main]`.
- Cosmetic: the `Repository` URL is lowercase `nikkosmo` (`pyproject.toml:16`) while the remote is `NikKosmo`. It works on GitHub; matching it is tidy.

## 8. TODO-ready items (in order)

This repo has no `TODO.md` yet. The first item creates it; the rest of the claude-runner list goes into it.

### claude-runner

```
- [P1] [ ] Create TODO.md and copy the claude-runner items of this proposal into it `2026-11-30` #docs
- [P1] [ ] Tag f2ac92d as annotated v0.1.0 and document the 0.x versioning and consumer-bump rule in AGENTS.md `2026-11-30` #release
- [P1] [ ] Make one hand-made bootstrap commit: exact tool pins; pyright strict on src (tests standard) with src errors fixed via a typed _as_object helper; 6 match= and 37 -> None test fixes; ruff C901, PLR0911/0912/0913/0915, ARG (tests exempt), PT, ANN, DTZ, BLE, PGH003/004; test-only _ensure_nohooks_dir coverage and 100 percent branch gate; quality-gate.yaml with watch list and tests, lint, format, types, dead-code, duplication, no-suppressions and test-asserts checks `2026-11-30` #quality
- [P1] [ ] Run CI on push to main and on Python 3.11 and 3.12, with pyright run without a path `2026-11-30` #ci
- [P2] [ ] Add README.md with git-only install, PyPI name warning, public API and version policy `2026-11-30` #docs
- [P2] [ ] Add an MIT LICENSE file matching pyproject.toml `2026-11-30` #docs
- [P2] [ ] Fix AGENTS.md workspace note and point its commands to quality-gate.yaml `2026-11-30` #docs
- [P2] [ ] Add .DS_Store, .env and .coverage to .gitignore `2026-11-30` #hygiene
- [P2] [ ] Send the prompt to claude -p on stdin and release 0.2.0; done when the prompt is never in argv, input= is always set and a real claude -p smoke test passes `2026-11-30` #fix
- [P2] [ ] Put at most the last 500 characters of stderr in the ClaudeError message and keep all of it on exc.stderr; ship in 0.2.0 as the first option (a) step `2026-11-30` #fix
- [P3] [ ] Write the option (a) scope rule and behaviour contract into AGENTS.md (blocked: owner decides option (a)) `2026-11-30` #docs #blocked
- [P3] [ ] Make JSON object and array parsing public as a later option (a) step, after the stderr tail (blocked: owner decides option (a)) `2026-11-30` #feature #blocked
```

The bootstrap commit comes before any delivery-boy card. The two `#fix` items ship together as 0.2.0, and each consumer that wants it then gets its own bump PR.

The next four lists are for other repos. They are **manual edits**; do the pins after the `v0.1.0` tag exists.

### loom (manual; no gate yet)

```
- [P1] [ ] Pin claude-runner to @v0.1.0 in requirements.txt `2026-11-30` #deps
- [P2] [ ] Fix or delete scripts/generate_practice.py, which imports a nonexistent claude_runner.run `2026-11-30` #bug
```

### german (manual; no gate yet)

```
- [P1] [ ] Pin claude-runner to @v0.1.0 in requirements.txt and change the @main reinstall hint in card_generator.py to pip install -r requirements.txt `2026-11-30` #deps
```

### english (manual; no gate yet)

```
- [P1] [ ] Pin claude-runner to @v0.1.0 in requirements.txt and change the @main reinstall hint in card_generator.py to pip install -r requirements.txt `2026-11-30` #deps
```

### delivery-boy (manual)

```
- [P1] [ ] Remove the unused claude-runner dependency from requirements.txt and check the claude_runner mentions in AGENTS.md `2026-11-30` #deps
```

## 9. Commands (all at `f2ac92d`)

Run from the claude-runner root. `DBV` = `../delivery-boy/.venv/bin`.

- **M1** `git rev-parse HEAD` → `f2ac92dc1a2a7804b1571a490884c7fb797c86be`; `git status --short --branch` → `## main...origin/main`
- **M2** `git tag` → (empty)
- **M3** `git log --format=%h%x20%ad%x20%s --date=short` → 6 commits, 2026-03-23 … 2026-09-24
- **M4** `git log --format=%h --numstat` → per-commit line churn
- **M5** `git log --format=%h --name-only --since=180.days` → `f2ac92d`, `7734526` (both `runner.py` + `test_runner.py`)
- **M6** `git log --format=%h%x20%s -L31,77:src/claude_runner/runner.py --no-patch` → 4 commits
- **M7** `git log --format=%h%x20%s -L152,182:src/claude_runner/runner.py --no-patch` → 1 commit
- **M8** `$DBV/ruff check --isolated --line-length 100 --select F,E,W,UP,B,SIM,RUF,PGH003,PGH004,PT,TID251,ARG,C901,PLR0911,PLR0912,PLR0913,PLR0915,DTZ,BLE --statistics src tests` → no findings
- **M9** `$DBV/ruff check --isolated --select PT --config "lint.flake8-pytest-style.raises-extend-require-match-for=['claude_runner.ClaudeError','claude_runner.ClaudeTimeoutError','claude_runner.JsonParseError']" --output-format concise tests` → 6 × PT011
- **M10** `$DBV/ruff check --isolated --select C901,PLR0911,PLR0912,PLR0913,PLR0915,ARG,PT,DTZ,BLE,TID251,S,PL,ANN --output-format concise src tests` → 104; `src/`: S603 ×1 (`:56`), PLR2004 ×1 (`:143`); rest tests; "37 unsafe fixes"
- **M11** `$DBV/vulture src tests --min-confidence 60` → 32, all in tests
- **M12** `$DBV/jscpd src tests --reporters console` → 0 clones, 2 files, 471 lines. The gate form is in § 2.9.
- **M13** `.venv/bin/pyright -p .` → 0 errors (repo config, basic; pyright 1.1.414)
- **M14** An earlier measurement run on the same commit with pinned tools (2026-11-14): strict 4 errors / 2 in `src/` / 2 of the unknown kind; ANN in tests 37; complexipy max 10; deptry 0; suppressions 0/0/0/0; vulture@60 `src/` 0
- **M15** Search for `claude[-_]runner` in `../*/requirements*.txt` → `@main` in loom:9, german:15, english:12, delivery-boy:2
- **M16** `../<repo>/.venv/lib/python3.12/site-packages/claude_runner-0.1.0.dist-info/direct_url.json` → `commit_id` `f2ac92d` (loom, german, english), `005a64d` (delivery-boy)
- **M17** Search for `from claude_runner|import claude_runner` in sibling repos (excluding `.venv`) → hits listed in § 6
- **M18** `git log --oneline --grep=Claude-Session` → `f2ac92d`, `7734526`
- **M19** Count of `def test_` in `tests/test_runner.py` → 37

**Not measured:** test run and coverage; pyright strict re-run (M14 is used); pyright `standard` on tests; the exact source diff `005a64d..f2ac92d` (equivalence comes from M4's add-and-revert).

## Adversarial review

An independent reviewer attacked this proposal and re-ran the numbers; the outcome of each finding is below, and adopted changes are already applied above.

- **F1** (adopted): the old order could not run through delivery-boy, so setup is now one hand-made bootstrap commit.
- **F2** (adopted): strict tests would force an undecided API choice, so strict covers `src/` and tests stay at `standard`.
- **F3** (adopted): `ARG` stays exempt on tests, as in both sibling repos.
- **F4** (adopted): R1 and R4 change behaviour, so they are tagged `#fix` and have acceptance criteria.
- **F5** (adopted): coverage of `_ensure_nohooks_dir` needs only a test, with no source change.
- **F6** (adopted): R1's evidence was overstated; stdin inheritance now leads.
- **F7** (adopted): the exact jscpd command is written out, scoped to `src` and `tests`.
- **F8** (adopted): TODO items are split by repo, consumer edits are marked manual, and creating `TODO.md` is an item.
- **F9** (adopted): german and english also need their `@main` reinstall hint changed.
- **F10** (adopted): option (a) items are blocked on the decision, and the first step is the stderr tail.
- **F11** (adopted): consumers bump only on a minor release or a fix they need.
- **F12** (adopted): removing the delivery-boy dependency includes checking its AGENTS.md mention.
- **F13** (adopted): the origin of loom's broken script is now cited from loom's TODO.
- **F14** (adopted): two PT011 sites check the message, not three.
- **F15** (adopted): running `pyright` with no path is now part of the CI item.
- **Re-run correction** (adopted): only 2 of the 4 strict errors are of the unknown kind, not all 4.

## Glossary

- **ANN / ANN201**: ruff rules for missing type annotations; 201 = missing return type on a public function.
- **ARG / ARG002**: ruff rules for unused function/method arguments; 002 = unused method argument.
- **BLE / BLE001**: "blind except", catching bare `Exception`.
- **Bootstrap commit**: the one hand-made commit that sets up the gate.
- **C901**: McCabe cyclomatic complexity above 10.
- **complexipy**: a cognitive-complexity measurer.
- **delivery-boy**: the sibling tool that runs coding tasks ("cards") and checks each change against the repo's gate.
- **deptry**: checks declared vs. actually imported dependencies.
- **diff-cover**: coverage measured only on changed lines.
- **DTZ**: ruff rules against naive (timezone-less) datetimes.
- **Gate / `quality-gate.yaml`**: the list of checks every change must pass. Its `watch:` list names the settings files whose edits raise `gate-config-changed`.
- **jscpd**: copy-paste (clone) detector.
- **Option (a)**: making claude-runner the shared home for the `claude` plumbing of german, english and loom.
- **PGH003/PGH004**: blanket `# type: ignore` / blanket `# noqa` without a code.
- **PLR0911/0912/0913/0915**: too many returns / branches / arguments / statements.
- **PLR2004**: magic number in a comparison.
- **PLW1514**: `open()` without `encoding=` (preview-only in ruff 0.17.5).
- **PT / PT011**: pytest-style rules; 011 = `pytest.raises` without `match=` for a listed exception.
- **pyright standard / strict**: strict is pyright's strictest mode and also reports values whose type is unknown; standard is the middle level.
- **S / S101 / S108 / S603**: bandit security rules: `assert` used, hard-coded `/tmp` path, subprocess call.
- **SHA**: a git commit id. Short form = first 7 characters.
- **SemVer / 0.x**: semantic versioning. Before 1.0, a minor bump marks a breaking change.
- **TID251**: banned-API imports (delivery-boy bans `subprocess` outside its process module).
- **vulture**: dead-code finder. 60 = minimum confidence percent.
