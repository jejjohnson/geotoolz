# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Package rules load on demand.** Each `packages/<package>/CLAUDE.md`
  imports that package's `AGENTS.md`, so its layout and conventions are in
  context whenever you work on files there. Read the root "Reuse before you
  write" table before adding any helper.
- **Subagent** `reuse-reviewer` (`.claude/agents/`): a read-only check that a
  diff does not re-implement something in `docs/capabilities.md` or a
  shared `_src/` toolkit. Run it once, before the pull request, on new helpers, readers or
  modules; `geotoolz-review` uses it.
- **GitHub** — when the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
