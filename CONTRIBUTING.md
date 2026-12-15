# Contributing

See the full contributor guide at [docs/contributing.md](docs/contributing.md) for:

- Label taxonomy (`type:*`, `area:*`, `layer:*`, `wave:*`, `priority:*`)
- Epics (`type:epic`) and their native sub-issues
- Issue format conventions (`.github/ISSUE_TEMPLATE/`)
- Relationships: native sub-issue and blocked-by links, and a `## Related` block
- Pre-commit checklist and quality gates

Bootstrap the standard label set for a fresh clone of this template:

```bash
uv run poe gh-labels
```

Commit messages follow the [Conventional Commits](https://www.conventionalcommits.org/) spec — enforced on PR titles by CI.
