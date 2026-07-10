# Contributing to Optimax

Thank you for your interest in contributing to Optimax! We welcome contributions from the community and are pleased to have you join us.

## Getting Started

1. Fork the repository on GitHub.
2. Clone your fork locally.
3. Create a virtual environment and install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
4. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

## Development Workflow

1. Create a new branch for your feature or bug fix:
   ```bash
   git checkout -b feature/my-feature
   ```
2. Make your changes, following our coding standards.
3. Write or update tests as needed.
4. Run the test suite:
   ```bash
   pytest
   ```
5. Run linting and type checking:
   ```bash
   ruff check .
   black --check .
   mypy optimax
   ```
6. Commit your changes with a clear, descriptive message following conventional commits.
7. Push your branch and open a pull request.

## Coding Standards

- Follow PEP 8.
- Use type hints everywhere.
- Write docstrings for all public modules, classes, and functions using Google style.
- Maintain test coverage above 90%.
- Keep functions small and focused.
- Write modular, scalable code.

## Reporting Issues

When reporting issues, please include:
- A clear description of the problem.
- Steps to reproduce.
- Expected vs. actual behavior.
- Environment details (OS, Python version, PyTorch version, hardware).
- Relevant code snippets or logs.

## Security

Please see our [Security Policy](SECURITY.md) for reporting vulnerabilities. Do not open public issues for security problems.

## Code of Conduct

Be respectful, constructive, and inclusive. Harassment or discrimination of any kind will not be tolerated.

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.
