# Contributing to backend-fingerprint

Thank you for your interest in contributing! This document outlines the workflow, code standards, and review process.

## Development Workflow

We use a **feature-branch workflow** with pull requests.

### 1. Create an Issue First

Before starting work, [open an issue](https://github.com/alekseybb197/backend-fingerprint/issues) describing:
- The bug or feature
- Expected behavior
- Steps to reproduce (for bugs)

This prevents duplicate work and allows discussion before implementation.

### 2. Branch Naming

Create a branch from `main` with a descriptive name:

```bash
git checkout main
git pull origin main
git checkout -b feature/42-add-healthcheck-endpoint
# or
git checkout -b fix/56-memory-leak-in-tracer
# or
git checkout -b docs/update-install-guide
```

Prefix conventions:
- `feature/` — new functionality
- `fix/` — bug fixes
- `docs/` — documentation changes
- `refactor/` — code refactoring without behavior change
- `build/` — build system, packaging, CI
- `test/` — adding or fixing tests

Include the issue number when applicable.

### 3. Make Changes

- Write clean, documented code
- Follow the style of the surrounding code
- Add type hints to public functions
- Add or update tests for any new behavior

### 4. Local Quality Checks

Before pushing, run:

```bash
# Create the virtual environment once (from the project root)
python3 -m venv venv

# Install development dependencies (pytest, PyInstaller)
./venv/bin/pip install -r requirements.txt

# Tests
./venv/bin/python -m pytest -q

# CLI smoke check
./venv/bin/python -m backend_fingerprint --help

# Binary build (optional)
scripts/build.sh
```

### 5. Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add multi-backend YAML validation
fix: resolve BrokenPipeError on SSE streaming
docs: update environment variable reference
refactor: extract config parsing to separate module
test: add unit tests for stats.py
build: update PyInstaller spec for new resource
```

### 6. Open a Pull Request

Push your branch and open a PR against `main`:

```bash
git push -u origin feature/42-add-healthcheck-endpoint
```

**PR Requirements:**
- [ ] Description explains what and why
- [ ] All tests pass (`./venv/bin/python -m pytest -q`)
- [ ] Tests added/updated for new code
- [ ] Documentation updated if behavior changed
- [ ] `changelog.md` updated for user-visible changes

### 7. Review Process

- PRs require **1 approving review** before merge
- Currently, the maintainer (`@alekseybb197`) is the sole approver
- Tests must pass before merge
- Squash-merge is preferred for clean history

## Code Standards

### Python Style
- PEP 8 compliant
- Double quotes for strings
- Type hints on all public functions

### Testing
- Unit tests in `tests/`
- Name tests descriptively: `test_<function>_<scenario>`
- Use pytest fixtures for shared setup
- Aim for >80% coverage on new code

## Getting Help

- Open a [Discussion](https://github.com/alekseybb197/backend-fingerprint/discussions) for questions
- Comment on the relevant issue for clarification
- Tag `@alekseybb197` in PRs if stuck
