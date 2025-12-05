# Maintainers Guide

Use this document as the “agent instructions” for keeping repository docs and processes synchronized. Whenever you touch code or configuration, run through the checklist before declaring work finished.

## Core documentation set
- `README.md` — update for setup steps, dependencies, CLI/notebook usage, repo layout changes.
- `docs/PLAN.md` — update task status, add sub-tasks, record decisions and blockers.
- `docs/PROJECT_CONTEXT.md` — capture domain knowledge, data quirks, assumptions, stakeholder expectations.
- `docs/MAINTAINERS.md` — extend when new documentation rules or artifacts appear.

## Documentation sync checklist
1. **Classify the change** (schema, parser, config, infra, docs).
2. **Update relevant docs** per the list above.
3. **State the doc updates in summaries** (e.g., “README: add dataset instructions”).
4. **Verify git status** to ensure modified `.md` files are staged.

## Adding new docs
- Place new reference material inside `docs/`.
- Add a short description/link in `README.md` under “Documentation”.
- Update this guide if the new doc needs recurring maintenance (e.g., test matrix, release notes).

## Dependencies and environment
- Add dependencies with `uv add <pkg>` so `pyproject.toml` and `uv.lock` stay in sync.
- When pulling changes that touch deps, run `uv sync` to refresh `.venv`.
- If notebook usage changes (e.g., new plotting libs), mention them in `README.md` under setup/usage.
- Keep `docs/PLAN.md` updated when dependency decisions or toolchain changes occur.

Keeping docs current is part of the Definition of Done—treat it as non-optional.
