# Contributing to KernGraph

Thank you for your interest in contributing to KernGraph. Bug reports, documentation improvements, tests, performance work, and new algorithms are welcome.

## Before You Start

1. Search [existing issues](https://github.com/cellrishi-code/KernGraph/issues) and pull requests to avoid duplicate work.
2. For a substantial change, open an issue first to discuss the API, design, and implementation.
3. Keep changes focused. Avoid unrelated refactoring in the same pull request.

## Development Setup

KernGraph is a Rust workspace with Python bindings built using PyO3 and maturin.

You will need:

- Python 3.10 or newer
- Rust 1.78 or newer and Cargo
- A C build toolchain supported by your platform
- Git

Create an environment and install the development dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install maturin pytest psutil numpy networkx scipy
maturin develop
```

## Run the Tests

From the repository root:

```bash
cargo test --workspace --exclude kerngraph-python
pytest -v
```

For a release-mode local extension build:

```bash
maturin develop --release
```

Run formatting and lint checks before submitting Rust changes:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

If a platform-specific check cannot run in your environment, mention that in your pull request.

## Engineering Principles

1. Keep `kerngraph-core` independent of Python and optional subsystems.
2. Keep core graph algorithms and hot loops in Rust rather than moving them into Python.
3. Preserve compact data structures and avoid unnecessary per-node or per-edge Python dictionary allocations.
4. Distinguish graph-owned memory reported by `MemoryReport` from process RSS.
5. Add automated Rust and/or Python tests for every behavior change.
6. Preserve API consistency and document public API changes.
7. Treat performance claims as measurable: include reproducible benchmark methodology and workload details.

## Pull Request Process

1. Create a branch from the latest `main`.
2. Make a focused change and add tests.
3. Update relevant documentation and the changelog when appropriate.
4. Run the relevant test, formatting, and lint checks.
5. Open a pull request using the repository template. Explain the motivation, implementation, compatibility impact, and validation performed.
6. Be responsive to review feedback and keep the discussion constructive.

## Reporting Bugs and Requesting Features

Use the repository's [bug report](https://github.com/cellrishi-code/KernGraph/issues/new?template=bug_report.yml) or [feature request](https://github.com/cellrishi-code/KernGraph/issues/new?template=feature_request.yml) template.

Do not disclose security vulnerabilities in public issues. Follow [SECURITY.md](SECURITY.md) instead.

## Code of Conduct

Participation in the KernGraph community is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
