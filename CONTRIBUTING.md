# Contributing to Instrument Separator

Thank you for your interest in contributing to the Instrument Separator project! This document provides guidelines and information for contributors.

## Code of Conduct

This project follows a code of conduct that we expect all contributors to adhere to. Please be respectful and inclusive in all interactions.

## Getting Started

1. Fork the repository
2. Clone your fork locally
3. Create a new branch for your feature or bugfix
4. Install the development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

## Development Setup

### Prerequisites
- Python 3.8+
- Git
- CUDA (optional, for GPU training)

### Installation
```bash
git clone https://github.com/your-username/instrument-separator.git
cd instrument-separator
pip install -e ".[dev]"
```

### Running Tests
```bash
pytest tests/ --cov=src --cov-report=html
```

### Code Quality
```bash
# Format code
black src/ tests/
isort src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

## Contribution Guidelines

### Pull Request Process

1. **Create a feature branch** from `main`
2. **Make your changes** following the coding standards
3. **Add tests** for new functionality
4. **Update documentation** if needed
5. **Run tests** and ensure they pass
6. **Submit a pull request** with a clear description

### Coding Standards

- Follow PEP 8 style guidelines
- Use type hints for function parameters and return values
- Write docstrings for all public functions and classes
- Keep functions focused and small
- Use meaningful variable and function names

### Commit Messages

Use clear, descriptive commit messages:
```
feat: add new augmentation technique
fix: resolve memory leak in data loader
docs: update README with installation instructions
test: add unit tests for model architecture
```

### Testing

- Write unit tests for new functionality
- Ensure test coverage remains above 80%
- Test both CPU and GPU code paths when applicable
- Include integration tests for complex workflows

## Project Structure

```
instrument-separator/
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model architectures
│   ├── train.py           # Training script
│   ├── eval.py            # Evaluation script
│   ├── infer.py           # Inference script
│   ├── metrics.py         # Evaluation metrics
│   └── utils.py           # Utility functions
├── tests/                 # Test suite
├── demo/                  # Demo applications
├── scripts/               # Shell scripts
├── configs/               # Configuration files
├── notebooks/             # Jupyter notebooks
└── docs/                  # Documentation
```

## Areas for Contribution

### High Priority
- [ ] Additional model architectures
- [ ] Improved data augmentation techniques
- [ ] Better evaluation metrics
- [ ] Performance optimizations
- [ ] Documentation improvements

### Medium Priority
- [ ] Support for more audio formats
- [ ] Real-time inference capabilities
- [ ] Model compression techniques
- [ ] Additional baseline comparisons
- [ ] Web interface improvements

### Low Priority
- [ ] Mobile app integration
- [ ] Cloud deployment scripts
- [ ] Additional visualization tools
- [ ] Extended documentation

## Bug Reports

When reporting bugs, please include:

1. **Description** of the issue
2. **Steps to reproduce** the problem
3. **Expected behavior** vs actual behavior
4. **Environment details** (OS, Python version, etc.)
5. **Error messages** and stack traces
6. **Minimal code example** if applicable

## Feature Requests

For feature requests, please:

1. **Check existing issues** to avoid duplicates
2. **Describe the feature** clearly
3. **Explain the use case** and benefits
4. **Provide examples** if possible
5. **Consider implementation** complexity

## Code Review Process

All submissions require review before merging:

1. **Automated checks** must pass (tests, linting, type checking)
2. **Code review** by maintainers
3. **Testing** on different environments
4. **Documentation** updates if needed

## Release Process

Releases are managed by maintainers:

1. **Version bump** in `pyproject.toml`
2. **Changelog** update
3. **Tag creation** for the release
4. **Documentation** updates
5. **Distribution** to PyPI

## Questions?

- **GitHub Issues**: For bugs and feature requests
- **Discussions**: For general questions and ideas
- **Email**: For security issues or private matters

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (MIT License).

Thank you for contributing to Instrument Separator! 🎵
