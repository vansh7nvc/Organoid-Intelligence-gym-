# Contributing to OrganoidEnv

Thank you for your interest in contributing to **OrganoidEnv**! We welcome bug reports, feature requests, documentation improvements, and pull requests.

## Getting Started

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/vansh7nvc/Organoid-Intelligence-gym-.git
   cd Organoid-Intelligence-gym-
   ```
2. **Install development and platform dependencies**:
   ```bash
   pip install -e ".[dev,platform]"
   ```
3. **Run the verification suite** before making changes:
   ```bash
   python organoid_rl/tests/sanity_check.py
   pytest tests/ -v
   python scripts/verify_reproducibility.py
   ```

## Pull Request Guidelines

- Create a feature branch from `main` (e.g., `git checkout -b feat/my-change`).
- Keep changes focused and add or update unit tests in `tests/` for any new behavior.
- Ensure all `pytest tests/` checks pass and existing deterministic seeding behavior (`scripts/verify_reproducibility.py`) remains intact.
- Open a pull request against `main` with a clear summary of your changes and test results.

## Reporting Bugs & Feature Requests

Please open a [GitHub Issue](https://github.com/vansh7nvc/Organoid-Intelligence-gym-/issues) including:
- Your OS, Python version, and Brian2/NumPy versions
- Steps to reproduce or minimal code snippet
- Expected vs. observed behavior (or full traceback)
