# Contributing to `mhr-mocap`

Contributions, bug reports, benchmark reproductions, and pull requests are welcome!

## Development Setup

```bash
# Install in editable mode with dev & server dependencies
pip install -e ".[server,dev]"
```

## Running Checks Locally

All pull requests must pass linting and the standalone unit/API test suite:

```bash
# Lint with ruff
ruff check src tests tools

# Run unit, CLI, batch, and server tests (CPU-only, no checkpoints required)
PYTHONPATH=src pytest tests/ -v

# Build package artifacts and verify metadata
python -m build
twine check dist/*
```

## Guidelines

- **Keep default dependencies permissive (zero AGPL):** Do not add GPL/AGPL or non-commercial dependencies to the default `[project.dependencies]` in `pyproject.toml`. Optional integrations belong under `[project.optional-dependencies]`.
- **Keep unit tests self-contained:** Tests under `tests/` must run cleanly on CPU without requiring gated HuggingFace checkpoints or GPU hardware.
- **Document benchmark changes honestly:** Any algorithmic claim or benchmark update in `README.md` or `docs/BENCHMARKS.md` should include raw per-clip results in `benchmarks/` and specify the exact evaluation split, protocol, and version.
- **License:** By submitting a contribution, you agree that your contribution is licensed under the Apache License 2.0 ([LICENSE](LICENSE)).
