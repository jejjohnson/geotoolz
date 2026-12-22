---
name: pre-pr-check
description: Run the full pre-PR verification for the geotoolz workspace — lint, format, types, every affected package's tests with coverage, the capability index, the docs build, a no-extras install and a clean-checkout check. Use before committing, pushing or opening a pull request, and after any change to packaging, imports or public API.
---

# Pre-PR check

Run from the repo root once, before the pull request, and fix what fails. While you fix it, re-run only what failed; do not repeat a check that passed on the same files. Report results
honestly: what ran, what passed, what was skipped.

## Always

```bash
uv run --group lint ruff check .          # entire repo, incl. every tests/
uv run --group lint ruff format --check .
uv run poe typecheck                            # ty, from each package directory
uv run poe test                                 # the unit tier (CI runs it per package, only the affected ones)
uv run poe test-docs                            # the tests that read a README, a page or a notebook
```

While iterating, run the tests (with coverage) of the package you touched
from its directory — `cd packages/<package> && uv run pytest -q`; the
unit and docs tiers are `-m "not slow and not integration and not validation"` — but
`uv run poe test` must pass before the commit.

## When the public API changed

```bash
uv run poe capabilities                         # regenerate docs/capabilities.md
uv run python scripts/capabilities.py --check
```

The check also fails on a name two packages export for different objects —
rename rather than allowlist, unless the user decides otherwise.

## When docs changed

```bash
uv run poe docs        # needs mystmd: npm install -g mystmd
```

It builds the prose and notebooks with mystmd and the API reference with Zensical, both strict, and fails on any broken link.

## When packaging, extras or imports changed

- **No-extras install** — mirror `.github/workflows/environments.yml` for the
  package: a scratch environment with only its base dependencies and `dev`
  group (`UV_PROJECT_ENVIRONMENT=<scratch> uv sync --locked --package
  <dist> --no-default-groups --group dev`), then run that job's smoke
  script and the package's tests.
- **Everything is tracked** — `git status --ignored` must not list a new
  source file as ignored (a bare `build/` rule once swallowed
  `geocatalog/build/`). Then, **after committing** (the check reads the
  commit, not your working tree), check a clean checkout of it:
  `git worktree add --detach <scratch> HEAD`, run ruff and an import of
  every module there, and remove the worktree. Amend or add a commit for
  anything it finds.

## Before pushing

- Conventional Commits title with a lowercase subject; `!` and a
  `BREAKING CHANGE:` footer for a breaking change.
- Push only to your feature branch, only when asked.
