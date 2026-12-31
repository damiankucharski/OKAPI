# Contributing to OKAPI

Contributions, bug reports, and documentation improvements are welcome. This page outlines the development workflow and repository conventions.

## Development Setup

1. Clone or fork the repository:

    ```bash
    git clone https://github.com/damiankucharski/OKAPI.git
    cd OKAPI
    ```

2. Install `uv` if it is not already available:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

3. Synchronise the environment with all dependencies and extras:

    ```bash
    uv sync --all-groups --all-extras
    ```

4. Optionally install pre-commit hooks:

    ```bash
    uv run pre-commit install
    ```

## Code Style

OKAPI uses:

- [Ruff](https://github.com/astral-sh/ruff) for linting and formatting,
- [mypy](https://mypy.readthedocs.io/) for static type checking,
- Google-style docstrings for public classes and functions.

## Testing

Run the test suite:

```bash
make test
```

Run type checking:

```bash
make mypy
```

Run both checks together:

```bash
make test_all
```

Add focused regression tests when fixing bugs or introducing new operators.

## Documentation

Documentation is written in Markdown and built with MkDocs and the Material theme. API reference pages are generated from Python docstrings via `mkdocstrings`, and architectural figures are stored as standalone vector SVGs under `docs/assets/figures/`.

Preview the site locally:

```bash
make serve_docs
```

Then open `http://127.0.0.1:8000` in a browser.

## Pull Request Process

1. Create a branch from the target base branch (`main` for 2.0 maintenance, `dev` for ongoing development).
2. Keep changes focused and reviewable.
3. Run the test suite and verify any affected documentation builds cleanly.
4. Open a pull request describing the motivation, behaviour change, and verification performed.

## Reporting Issues

Open an issue on GitHub with:

- a concise title describing the behaviour,
- steps and minimal data shapes to reproduce the issue,
- relevant tracebacks, backend selection, and Python version.
