---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools build one site with a section per package (`docs/README.md` has the details): mystmd builds the prose and the notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API pages (`docs/<pkg>/api/`, and `api.md` for the single-page packages) from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, points the API pages' links into prose at the MyST pages, and fails on any broken link. Link from prose to an API object with `[name](xref:api#geoops.Name)` and to an API page by its deployed URL (`https://jejjohnson.github.io/geotoolz/reference/operators/api/core/`); a relative link into an API page publishes its Markdown source as a download, and the build fails on it. The READMEs set the bar and the docs follow it:

- **Pages** follow `.github/instructions/docs-pages.instructions.md`: one
  kind per page (landing / concepts / how-to / tutorial / reference), a
  landing page shaped like the package README, and code examples that are
  typed, shape-annotated (`# (C, H, W) dtype`) and self-contained.
  `uv run poe docs-check` (CI) parses every example and resolves every stack name
  it uses.
- **Notebooks** are committed executed (`.ipynb`, see
  `.github/instructions/docs-examples.instructions.md`).
- **Diagrams** are HTML files in `docs/assets/diagrams/` rendered to PNG with
  `render.py` — edit the HTML, re-render, commit both.
