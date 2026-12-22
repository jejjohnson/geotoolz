#!/usr/bin/env bash
#
# Bootstrap the standard label taxonomy for this template.
#
# Creates labels for: type / area / pkg / layer / wave / priority.
# Idempotent — uses `gh label create --force` so re-runs are safe.
#
# Usage:
#   bash .github/scripts/create-labels.sh
#   or:
#   uv run poe gh-labels
#
# Requires: `gh` CLI authenticated with repo scope.
#
# Customise by editing the `create` calls below; run again to apply.

set -euo pipefail

if ! command -v gh >/dev/null 2>&1; then
  echo "error: gh CLI not found on PATH. Install from https://cli.github.com/" >&2
  exit 1
fi

# Fail early with a clear message if gh is not authenticated.
if ! gh auth status >/dev/null 2>&1; then
  echo "error: gh is not authenticated. Run 'gh auth login' first." >&2
  exit 1
fi

create() {
  local name="$1"
  local color="$2"
  local desc="$3"
  gh label create "$name" --color "$color" --description "$desc" --force >/dev/null
  printf '  ✓ %s\n' "$name"
}

echo "Creating type:* labels..."
create "type:epic"        "5319e7" "Issues that ship together; children are sub-issues"
create "type:feature"     "a2eeef" "New feature or enhancement"
create "type:bug"         "d73a4a" "Something isn't working"
create "type:design"      "fbca04" "Design / ADR issue for a new API"
create "type:refactor"    "d4c5f9" "Restructure code without changing what it computes"
create "type:chore"       "c5def5" "Engineering maintenance"
create "type:docs"        "0075ca" "Documentation work"
create "docs:fix"            "0075ca" "Fix or update an existing docs page or notebook"
create "docs:tutorial"       "0075ca" "A new tutorial or notebook"
create "type:research"    "bfe5bf" "Comparative analysis / prior-art survey / investigation"
create "research:survey"     "bfe5bf" "Research that maps an external library or paper onto ours"
create "research:experiment" "bfe5bf" "Research that settles a question by experiment"
echo "Creating area:* labels..."
create "area:engineering" "0e8a16" "Build, packaging, CI, tooling"
create "area:testing"     "bfdadc" "Test suite"
create "area:docs"        "1d76db" "Docs + notebooks"
create "area:code"        "c2e0c6" "Source-code changes (catch-all fallback)"
# Edit / extend for your project. Common domain-specific areas:
#   area:algorithmic, area:integration, area:performance, area:security

echo "Creating pkg:* labels (one per workspace package)..."
create "pkg:geotoolz" "5319e7" "geotoolz umbrella (installs the geotoolz packages)"
create "pkg:geotoolz-array" "0e8a16" "geotoolz-array (geoarray)"
create "pkg:geotoolz-contracts" "bfdadc" "geotoolz-contracts (geocontracts)"
create "pkg:geotoolz-ops" "1d76db" "geotoolz-ops (geoops)"
create "pkg:geotoolz-patcher" "fbca04" "geotoolz-patcher (geopatcher)"
create "pkg:geotoolz-catalog" "d93f0b" "geotoolz-catalog (geocatalog)"
create "pkg:geotoolz-cloud" "c5def5" "geotoolz-cloud (geocloud)"
create "pkg:geotoolz-products" "f9d0c4" "geotoolz-products (geoproducts)"
create "pkg:xrtoolz" "b60205" "xrtoolz umbrella (installs the xarray lane)"
create "pkg:xrtoolz-ops" "006b75" "xrtoolz-ops (xrops)"
create "pkg:xrtoolz-products" "5d4037" "xrtoolz-products (xrproducts)"

echo "Creating Dependabot / misc labels..."
create "dependencies" "ededed" "Pull requests that update a dependency file"

echo "Creating layer:* labels (edit to match your project's layer stack)..."
create "layer:0-primitives" "fef2c0" "Layer 0 — pure primitives"
create "layer:1-components" "fbca04" "Layer 1 — components / services"
create "layer:2-models"     "d4c5f9" "Layer 2 — public API / wrappers"

echo "Creating wave:* labels (edit to match your release plan)..."
# Plain `wave:N` scheme — simple and matches the label format referenced in
# the epic issue templates. If you prefer descriptive slugs, add extras like
# `wave:0-bootstrap`, `wave:1-mvp` alongside the numeric base.
create "wave:0" "c2e0c6" "Wave 0"
create "wave:1" "bfd4f2" "Wave 1"
create "wave:2" "d4c5f9" "Wave 2"
create "wave:3" "f9d0c4" "Wave 3"
create "wave:4" "fef2c0" "Wave 4"

echo "Creating priority:* labels..."
create "priority:p0" "b60205" "Blocker for current wave"
create "priority:p1" "d93f0b" "High priority"
create "priority:p2" "fbca04" "Normal priority"

echo
echo "Done. View labels: gh label list"
