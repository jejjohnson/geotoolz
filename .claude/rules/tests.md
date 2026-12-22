---
paths:
  - "tests/**"
  - "packages/*/tests/**"
---

# Tests

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card (the capability index and the docs-path checks among them). A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation. A test that needs the network is always here, and one that calls a live API also carries `live`.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Each package runs from its own directory, so its own pytest configuration applies, as a lane of `[tool.geostack.ci]` in the root `pyproject.toml`. A pull request runs the lanes of the packages it changes and of every package that depends on them. The root `tests/` holds what reads the whole workspace (dependency rules, capability index, docs examples, family parity) or uses a package above the one it checks, and runs on any source change. Every lane but `workspace` and `geoops` fails on a skipped test, because CI installs every extra. Coverage of the unit tier, over all packages, is gated by `fail_under` in the root `pyproject.toml`; a package's own floor applies when you run its suite from its directory (`uv run poe test-cov`). `environments.yml` checks the base installs and the built distributions. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml`, `full-tests.yml`, `stack-top.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

Reproduce one job with `uv run --script .github/scripts/ci.py run unit --lane geocatalog`.

When a change touches packaging, extras or imports, also check what CI's
`environments.yml` checks (the package with no extras installed), and make
sure every new file is tracked: `git status` must not show it as ignored.
