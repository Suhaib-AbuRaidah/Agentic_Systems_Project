# Repository guidelines

## Project purpose

This repo is the AUB EECE 503P mechanism agent, built on
[Articraft](https://github.com/mattzh72/articraft). An LLM writes CAD and joints;
an independent verifier drives the motion and sends structured feedback for a
capped number of repair rounds. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Keep this repo simple. Preserve the core loop and the verifier, and leave behind
broad feature sets, data libraries, provenance systems, and heavy storage flows.

The core loop is:

```text
prompt -> model -> environment -> record
```

When you need behavior from articraft, read the source first and bring over
only the smallest idea needed for this repo. Prefer writing a clear new version
over copying a large module.

## Project shape

The Python package lives in `src/articraft/`.

Use these areas as the main boundaries:

- `api.py` owns the public sync/async generation functions and shared provider routing.
- `app.py` and `tui.py` own the CLI; `gui.py`, `gui_components.py` and
  `gui_runtime.py` own the desktop app (optional `gui` extra); `viewer.py` and
  `viewer.html` own the browser viewer.
- `agent/` owns the generate and compile loop, including the repair and cost caps.
- `agent/provider/` owns model adapters.
- `agent/workspace/` owns run creation and compile execution: where the agent works.
- `agent/_child_process.py` owns credential scrubbing and cross-platform process stopping.
- `compiler/` owns the compile and verifier, its result (including `review_reasons`),
  and the signals the agent reads.
- `sdk/` owns the build123d object API, joints, solvers, and export helpers.
- `prompts/` owns the agent prompts.
- `settings.py` owns default runtime settings; `.env.example` lists every variable.
- `agent/record.py` owns the JSON run record, the verdict, and conversation helpers.
- `tests/` owns pytest coverage for the package.
- `examples/solvers/` holds standalone solver CLIs and their sample input/output.

The GUI and viewer exist and are maintained; keep them thin layers over `api.py`
and the run record. Do not add a full local library, category system, record
manifest, paper tooling, or a broad provider matrix unless the user asks for it.

## Development commands

Use `uv` for local work.

```bash
uv sync --group dev
uv run pytest -q -m "not live and not volume"   # offline; no API calls
uv run ruff check .
uv run ruff format .
```

The live lane (`-m live`) makes paid calls with `OPENAI_API_KEY` from `.env`; it
skips when no key is set. The code must work on Linux, macOS, and Windows: use
`pathlib`, and stop child processes with the helpers in `agent/_child_process.py`.

The CLI entry point is:

```bash
uv run articraft
```

The compile worker entry point is:

```bash
uv run python -m articraft.compiler.worker <run_dir>
```

Prefer calling the compile worker through `LocalWorkspace` unless you are
debugging the worker itself.

## Coding style

Target Python 3.11 and keep the current style.

Use `from __future__ import annotations` in Python modules. Use explicit type
hints for public functions and helpers. Keep dataclasses and Pydantic models
small. Prefer plain functions and simple classes over new frameworks.

Write code in the articraft style: small, direct, and easy to fork. Favor
clear data shapes, compact helpers, and obvious control flow over defensive
frameworks, plugin systems, policy objects, registries, and broad fallback
machinery. Extensible should mean that a reader can understand the core idea and
edit it by hand, not that the repo grows a configurable abstraction layer.

When porting an Articraft idea, keep the useful behavior and drop the ceremony.
Prefer one readable module with a few plain dataclasses and functions over a
large subsystem split across many files. Avoid over-engineering for inputs this
repo does not produce. Keep tests focused on behavior and avoid repeating the
same assertions at every integration layer.

Ruff is configured with a line length of 100, Python 3.11 syntax, import
sorting, and double quotes.

## Change policy

Make narrow changes. Keep each module easy to read on its own.

Avoid hidden global state. Avoid background services. Avoid adding caches,
registries, database layers, or file layouts that are not needed for the small
reference flow.

Generated runs, result files, local secrets, virtual environments, and caches
should stay out of commits. If a new workflow writes generated files, either
write them under a clearly ignored folder or update `.gitignore` in the same
change.

## Testing

Add or update tests when behavior changes. Keep tests close to the code they
cover and name new files `test_<feature>.py`.

Prefer fast pytest tests that exercise the package directly. Use temporary
directories for compile and record tests. Do not require real model calls unless
the test is explicitly about a live adapter.

`tests/harness.py` is the modular test environment for agent-loop behavior:
scripted models and warm-worker compiles (`WarmEnvironment`) cover the full
loop without paid model calls. The live lane calls the real model. See
`tests/README.md` for the four lanes and when to use each. Keep the subprocess
worker contract covered in `test_compile.py`. A few exec-output timing tests
are known to flake on macOS; do not weaken them locally.

Run this before handing off a code change:

```bash
uv run pytest -q -m "not live and not volume"
uv run ruff check .
```
