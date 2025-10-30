# Contributing to MLPs Learn In-Context

Thank you for your interest in contributing to this project! This document provides guidelines for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/mlp-in-context.git`
3. Create a virtual environment: `python -m venv venv`
4. Install dependencies: `pip install -r requirements.txt`
5. Install development dependencies: `pip install -e ".[dev]"`

## Development Workflow

1. Create a new branch for your feature: `git checkout -b feature-name`
2. Make your changes
3. Run tests: `pytest tests/`
4. Format code: `black mlp_in_context/`
5. Check style: `flake8 mlp_in_context/`
6. Commit changes: `git commit -m "Description of changes"`
7. Push to your fork: `git push origin feature-name`
8. Submit a pull request

## Code Style

- Follow PEP 8 guidelines
- Use Black for code formatting (line length: 100)
- Add docstrings to all public functions and classes
- Include type hints where appropriate

## Testing

- Write tests for new features
- Ensure all tests pass before submitting PR
- Aim for >80% code coverage

## Documentation

- Update README.md if adding new features
- Add docstrings to new functions/classes
- Update CHANGELOG.md with notable changes

## Pull Request Process

1. Ensure your code follows the style guidelines
2. Update documentation as needed
3. Add tests for new functionality
4. Ensure all tests pass
5. Request review from maintainers

## Areas for Contribution

- New task implementations
- Additional analysis tools
- Performance optimizations
- Documentation improvements
- Bug fixes
- Example notebooks

## Questions?

Open an issue for questions or discussion about potential contributions.
