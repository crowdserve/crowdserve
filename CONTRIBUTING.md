# Contributing

Bug reports and pull requests are welcome. For a larger change, please open an issue first, so we can agree on the direction.

## Setup

You need Python 3.11 or newer, CMake and a C++20 compiler (GCC 11 or Clang 14).

```bash
git clone https://github.com/crowdserve/crowdserve
cd crowdserve
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

This builds the C++ runtime. Run it again after a change in `csrc/`.

## Tests

```bash
ruff check . && ruff format --check .
pytest -q
```

The C++ unit tests are built separately and run under sanitizers:

```bash
cmake -S . -B build-tests -DCROWDSERVE_BUILD_TESTS=ON -DCROWDSERVE_ENABLE_SANITIZERS=ON
cmake --build build-tests --parallel 2
ctest --test-dir build-tests --output-on-failure
```

Two groups of tests are skipped when they cannot run: `gpu` needs an NVIDIA GPU, and `hf_weights` needs the real model in the directory named by `CROWDSERVE_WEIGHTS`. CI runs neither. If you change the model, a kernel or the decode graphs, please run them, or say in the pull request that you could not.

## Rules

- A change of behaviour needs a test. Optimizations are compared with the plain version.
- A claim about speed needs a committed result in `benchmarks/results/`, measured before and after on the same machine.
- Nothing in `crowdserve/reference/` is used by the engine. It exists to check the C++ code.
- Commit messages start with `feat:`, `fix:`, `perf:`, `test:`, `bench:`, `docs:`, `refactor:` or `chore:`.

## Release a version

1. Change `__version__` in `crowdserve/__init__.py` and merge it to `main`.
2. On GitHub, open [a new release](https://github.com/crowdserve/crowdserve/releases/new), enter a new tag like `v0.1.0` for `main`, and publish the release.

The new tag starts `.github/workflows/release.yml`. It builds a wheel for every Python version, runs the tests against each one, and publishes them on PyPI. Zenodo archives the release and gives it a DOI. A version on PyPI can never be replaced, only followed by a new one.
