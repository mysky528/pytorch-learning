# AGENTS.md

## What this repo is

- A programmer-level PyTorch learning repo. Goal: go from zero to independently building,
  training, and fine-tuning models, then move toward LLM work.
- Scope: roughly 3–6 months, 8–15 h/week for the core part.
- Learning material lives in this repo as Jupyter notebooks and/or Markdown notes alongside code.
- Progress checkpoints (user-stated): can run end-to-end from data loading to saving a model;
  can explain why loss moves the way it does during training; can change an architecture and
  observe the effect. Aim examples and exercises at these.

## How to work here (user-stated principles)

- Code first, theory after: write and run code as soon as a concept comes up.
- Small projects drive the learning, on a fixed weekly practice cadence.
- Debug by running. Shape errors are expected — reproduce and fix them instead of reasoning
  abstractly about tensor dimensions.
- Get a clean, minimal training loop working before anything fancier. Do not start with large
  models, dense papers, or framework/abstraction layers.

## Hardware

- The same repo is used on two machines: WSL + RTX 4050 (CUDA) and Mac Mini M4 (MPS). Code must
  run on both — pick the device with a CPU fallback, never hardcode `cuda`.
- Keep `pyproject.toml` / `uv.lock` platform-neutral. Don't point torch at
  `https://download.pytorch.org/whl/cu*`: those indexes ship no macOS wheels, so the Mac's
  `uv sync` breaks. The default PyPI wheel is already CUDA 13.2 on Linux and MPS-capable on
  macOS.
- `scripts/check_env.py` shows the `cuda → mps → cpu` fallback pattern to copy.
- Larger runs move to Colab Pro / cloud GPU later (or a local GPU if one is available). Flag
  anything that needs a GPU rather than making it the default path.

## Repo state (verified 2026-12-13)

- Nothing is committed yet. The working tree holds the skeleton, all untracked: `pyproject.toml`,
  `uv.lock`, `.python-version`, `scripts/`, `notes/`, `notebooks/`, `README.md`, `AGENTS.md`.
  `origin` has no refs either.
- Branch `main` tracks `origin/main`.
- GitHub traffic is SSH, not HTTPS. `.git/config` stores `https://github.com/...`, but a global
  `url.git@github.com:.insteadOf https://github.com/` rewrite in `~/.gitconfig` makes
  `git remote -v` report `git@github.com:...`. Expect SSH keys (not a token) for fetch/push,
  and don't "fix" the stored URL.

## Python env & deps

- Dependencies are managed with **uv** (user-stated). uv 0.7.6 is installed at
  `/opt/homebrew/bin/uv` (Homebrew).
- The project exists: `pyproject.toml` (requires-python >=3.12) plus `uv.lock`; `.python-version`
  pins 3.12. Runtime deps: `torch`, `numpy`, `matplotlib`. Dev group: `jupyterlab`, `ipykernel`,
  `ruff`.
- The default index is the TUNA mirror (`[[tool.uv.index]]` in `pyproject.toml`). Direct PyPI
  measured 44 KB/s on this network and the 132 MB torch wheel kept timing out / resetting; the
  mirror measured ~25 MB/s. Keep that index — plain `uv add` picks it up.
- Run everything through uv (`uv run ...`, `uv sync`, `uv add ...`) — not `python3` or `pip`.
  `python3` on PATH is a pyenv shim (3.13.0), separate from uv-managed interpreters (3.12.10 and
  3.13.3 under `~/.local/share/uv/python`), so a bare `python3` bypasses the project environment.
- Verified installed on the Mac: Python 3.12.10, torch 2.15.0, numpy 2.5.5, matplotlib 3.11.2,
  ruff 0.17.7, jupyterlab 4.6.7; MPS available.

## Layout & entrypoints

- `notebooks/chNN/` — Jupyter experiments grouped by chapter (`ch00` = environment setup,
  `ch01` = tensors, ...). `notes/` — Markdown notes. `scripts/` — runnable `.py` scripts.
  `data/` — datasets, gitignored and created on demand.
- There is no Python package (`uv init --bare`): this is a flat learning repo, so scripts run by
  path (`uv run scripts/check_env.py`) and nothing is importable as `pytorch_learning`.
- Name files by topic/chapter so the order stays stable: `notes/00_setup_environment.md`,
  `notebooks/ch00/pytorch_mac_env.ipynb`.
- `scripts/check_env.py` is the smoke test for a fresh environment: torch version plus device
  selection with CPU fallback.
- Notebooks are executed with their outputs kept in the file (ch00 was executed in place) — the
  outputs are part of the notes.
- Generated artifacts land in `checkpoints/` and `data/`; both are gitignored, so save model
  weights there, never in the repo root.

## Verify commands

- Sync first: `uv sync` (installs from `uv.lock`).
- Environment smoke test: `uv run scripts/check_env.py` — prints Python/torch versions and the
  selected device. Run this after any dependency change.
- Lint: `uv run ruff check .` · Format: `uv run ruff format .` (`--check` to only report).
  Config is `[tool.ruff]` in `pyproject.toml` (line-length 100, target py312).
- Notebooks: `uv run jupyter lab`.
- No test suite and no CI yet. Each new project should ship its own runnable check script, the
  way `scripts/check_env.py` does.

## Still unknown

### Git & PR conventions

- TODO: no commits exist, so there is no commit or branch convention to infer.

## Maintaining this file

- Record only what is verifiable from config, scripts, or lockfiles, or what the user states
  explicitly; skip generic Python/PyTorch advice.
- Replace a TODO section as soon as the corresponding code lands, and drop sections that stay empty.
