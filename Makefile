# =============================================================================
# geotoolz Makefile
# =============================================================================
#
# PREREQUISITES:
#   - uv installed  (https://github.com/astral-sh/uv)
#   - git available in PATH
#   - Copy .env.example to .env and fill in any overrides (optional)
#
# QUICK START:
#   make help          # Show all available commands
#   make install       # Install all dependency groups
#   make test          # Run tests
#   make lint          # Lint with ruff
#   make format        # Format with ruff
#
# =============================================================================

# ---------------------------------------------------------------------------
# .env support
# Silently include the .env file; missing file is fine - guard targets catch it.
# ---------------------------------------------------------------------------
-include .env
ifneq (,$(wildcard .env))
ENV_VARS := $(shell grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env | cut -d= -f1 | xargs)
export $(ENV_VARS)
endif

# ---------------------------------------------------------------------------
# Calculated variables
# ---------------------------------------------------------------------------
GIT_HASH := $(shell git rev-parse --short HEAD 2>/dev/null || echo "unknown")
PKG_VERSION := $(shell grep -E '^version\s*=' pyproject.toml 2>/dev/null \
	| sed -E 's/.*"([^"]+)".*/\1/' || echo "unknown")

# ---------------------------------------------------------------------------
# Paths (override via .env or command line)
# ---------------------------------------------------------------------------
PKGROOT ?= src/geoops

# ---------------------------------------------------------------------------
# ANSI colours
# ---------------------------------------------------------------------------
BLUE   := \033[36m
YELLOW := \033[33m
GREEN  := \033[32m
RED    := \033[31m
RESET  := \033[0m

# ---------------------------------------------------------------------------
# Guard pattern — usage: add check-env-VARNAME as a prerequisite
# Example:  my-target: check-env-MY_VAR
# ---------------------------------------------------------------------------
check-env-%:
	@if [ -z "$($*)" ]; then \
		printf "$(RED)❌  $* is not set.$(RESET)\n"; \
		printf "$(YELLOW)   Add it to .env or pass inline: make <target> $*=value$(RESET)\n"; \
		exit 1; \
	fi

# ---------------------------------------------------------------------------
# Phony declarations
# ---------------------------------------------------------------------------
.PHONY: test test-docs test-extended test-all help install lint imports format typecheck test-doctest test-cov \
        precommit build clean version docs docs-check docs-api docs-serve \
        gh-labels gh-sub gh-block gh-show

.DEFAULT_GOAL := help

# ===========================================================================
##@ Meta
# ===========================================================================

help: ## 📚 Show this help menu
	@printf "$(YELLOW)🐍 geotoolz$(RESET)\n"
	@printf "%s\n" "-----------------------------------------------------------"
	@awk 'BEGIN {FS = ":.*##"; printf ""} \
	     /^[a-zA-Z_-]+:.*?##/ { printf "  $(BLUE)%-18s$(RESET) %s\n", $$1, $$2 } \
	     /^##@/ { printf "\n$(YELLOW)%s$(RESET)\n", substr($$0, 5) } ' \
	     $(MAKEFILE_LIST)

version: ## 📋 Display package version and git hash
	@printf "$(YELLOW)📋 Version Info$(RESET)\n"
	@printf "%s\n" "-----------------------------------------------------------"
	@printf "$(GREEN)Package : $(PKG_VERSION)$(RESET)\n"
	@printf "$(BLUE)Git hash: $(GIT_HASH)$(RESET)\n"

# ===========================================================================
##@ Setup
# ===========================================================================

install: ## 📦 Install all dependency groups via uv + pre-commit hooks
	@printf "$(YELLOW)>>> Installing all dependencies...$(RESET)\n"
	uv sync --all-packages --all-groups --all-extras
	uv run pre-commit install
	@printf "$(GREEN)>>> ✅ Installation complete!$(RESET)\n"

# Convenience: copy .env.example → .env if .env is missing
init: ## 🔧 Bootstrap .env from .env.example (skip if .env already exists)
	@if [ -f .env ]; then \
		printf "$(YELLOW)>>> .env already exists — skipping.$(RESET)\n"; \
	else \
		cp .env.example .env; \
		printf "$(GREEN)>>> ✅ .env created from .env.example$(RESET)\n"; \
	fi

# ===========================================================================
##@ Quality
# ===========================================================================

lint: ## 🧹 Lint code with ruff (no auto-fix) and check the import contracts — entire repo
	@printf "$(YELLOW)>>> Running ruff check...$(RESET)\n"
	uv run --group lint ruff check .
	uv run --group lint lint-imports
	@printf "$(GREEN)>>> ✅ Lint passed!$(RESET)\n"

imports: ## 🔗 Check the import contracts ([tool.importlinter] in pyproject.toml)
	uv run --group lint lint-imports

format: ## 🖊️  Format code with ruff (format + auto-fix) — entire repo
	@printf "$(YELLOW)>>> Running ruff format + fix...$(RESET)\n"
	uv run --group lint ruff format .
	uv run --group lint ruff check --fix .
	@printf "$(GREEN)>>> ✅ Format complete!$(RESET)\n"

typecheck: ## 🔬 Type-check with ty (all packages)
	@printf "$(YELLOW)>>> Running type checks...$(RESET)\n"
	cd packages/geotoolz-ops && uv run --group typecheck ty check src/geoops
	cd packages/geotoolz-patcher && uv run --group typecheck ty check src/geopatcher
	cd packages/geotoolz-catalog && uv run --group typecheck ty check src/geocatalog
	cd packages/geotoolz-products && uv run --group typecheck ty check src/geoproducts
	cd packages/geotoolz-cloud && uv run --group typecheck ty check src/geocloud
	cd packages/geotoolz-array && uv run --group typecheck ty check src/geoarray
	cd packages/xrtoolz-products && uv run --group typecheck ty check src/xrproducts
	cd packages/xrtoolz-ops && uv run --group typecheck ty check src/xrops
	@printf "$(GREEN)>>> ✅ Type check passed!$(RESET)\n"

# ===========================================================================
##@ Testing
# ===========================================================================

test: ## 🧪 Run the unit tier: unmarked tests, no coverage
	@printf "$(YELLOW)>>> Running the unit tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run unit
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-docs: ## 📚 Run the tests that read a README, a page or a notebook
	@printf "$(YELLOW)>>> Running the docs tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run docs
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-extended: ## 🐢 Run the slow and integration tests (CI runs them after the merge)
	@printf "$(YELLOW)>>> Running the extended tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run extended
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-all: ## 🧪 Run every tier, validation included
	@printf "$(YELLOW)>>> Running every test...$(RESET)\n"
	uv run --script .github/scripts/ci.py run all
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-doctest: ## 📚 Run the xrops docstring examples (doctests): xrops.Operator, xrops.grad
	cd packages/xrtoolz-ops && uv run pytest --doctest-modules src/xrops/_src src/xrops/grad --no-cov -q

test-cov: ## 📊 Run every package's unit and docs tests with its own coverage floor
	@printf "$(YELLOW)>>> Running tests with coverage...$(RESET)\n"
	for package in geotoolz-ops geotoolz-array geotoolz-patcher geotoolz-catalog geotoolz-cloud geotoolz-products xrtoolz-ops xrtoolz-products; do \
		(cd packages/$$package && uv run pytest -v -m "not slow and not integration and not validation") || exit 1; \
	done
	@printf "$(GREEN)>>> ✅ Coverage reports generated!$(RESET)\n"

# ===========================================================================
##@ Pre-commit
# ===========================================================================

precommit: ## 🪝 Run pre-commit hooks on all files
	@printf "$(YELLOW)>>> Running pre-commit...$(RESET)\n"
	uv run pre-commit run --all-files
	@printf "$(GREEN)>>> ✅ Pre-commit passed!$(RESET)\n"

# ===========================================================================
##@ Build
# ===========================================================================

build: ## 🏗️  Build Python wheel and sdist
	@printf "$(YELLOW)>>> Building package...$(RESET)\n"
	uv build
	@printf "$(GREEN)>>> ✅ Build complete — see dist/$(RESET)\n"

clean: ## 🗑️  Remove build artefacts and cache directories
	@printf "$(YELLOW)>>> Cleaning up...$(RESET)\n"
	rm -rf dist/ build/ .eggs/ *.egg-info
	rm -rf .pytest_cache/ .ruff_cache/ .mypy_cache/
	rm -f .coverage coverage.xml
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@printf "$(GREEN)>>> ✅ Clean complete!$(RESET)\n"

# ===========================================================================
##@ Docs
# ===========================================================================

docs: ## 📖 Build the site (MyST prose + Zensical API) into public/ and check its links
	uv run --group docs python scripts/build_docs.py

capabilities: ## 🗂️  Regenerate docs/capabilities.md (every public name in the stack)
	uv run python scripts/capabilities.py

docs-check: ## 🔎 Check every docs / README example parses and its stack names exist
	uv run python scripts/check_docs.py

docs-api: ## 📚 Build only the Zensical API reference into site/
	PYTHONPATH=docs/hooks uv run --group docs zensical build --strict

docs-serve: docs ## 🌐 Build, then serve the assembled site at http://127.0.0.1:8000
	uv run python -m http.server 8000 --directory public

gh-labels: ## 🏷️  Bootstrap the GitHub label taxonomy (type / area / layer / wave / priority)
	bash .github/scripts/create-labels.sh

gh-sub: ## 🔗 Link CHILDREN as sub-issues of PARENT (e.g. make gh-sub PARENT=7 CHILDREN="42 43 44")
	@test -n "$(PARENT)"   || { echo "error: PARENT=<issue-number> required"   >&2; exit 1; }
	@test -n "$(CHILDREN)" || { echo "error: CHILDREN=\"<a> <b> ...\" required" >&2; exit 1; }
	bash .github/scripts/link-issues.sh sub $(PARENT) $(CHILDREN)

gh-block: ## 🚧 Mark ISSUE as blocked by BLOCKED_BY (e.g. make gh-block ISSUE=44 BLOCKED_BY=43)
	@test -n "$(ISSUE)"      || { echo "error: ISSUE=<issue-number> required"      >&2; exit 1; }
	@test -n "$(BLOCKED_BY)" || { echo "error: BLOCKED_BY=<issue-number> required" >&2; exit 1; }
	bash .github/scripts/link-issues.sh block $(ISSUE) $(BLOCKED_BY)

gh-show: ## 🔍 Show parent / sub-issues / blocking / blocked-by for ISSUE
	@test -n "$(ISSUE)" || { echo "error: ISSUE=<issue-number> required" >&2; exit 1; }
	bash .github/scripts/link-issues.sh show $(ISSUE)
