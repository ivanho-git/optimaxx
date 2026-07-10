# Contributing Guide

Thank you for contributing to Optimax!

## Setup

```bash
git clone https://github.com/optimax-ai/optimax.git
cd optimax
pip install -e ".[dev]"
pre-commit install
```

## Running Tests

```bash
pytest
```

## Code Style

- PEP 8
- Type hints everywhere
- Google-style docstrings
- Black formatting
- Ruff linting
- MyPy strict mode

## Pull Request Process

1. Create a feature branch.
2. Add tests for new functionality.
3. Ensure >90% coverage.
4. Update documentation.
5. Open a PR with a clear description.
