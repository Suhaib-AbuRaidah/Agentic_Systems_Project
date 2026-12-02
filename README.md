# Mechanism agent with an independent motion verifier

AUB EECE 503P/798S Agentic Systems project. Built on [Articraft](#built-on-articraft).

## Start here

**The problem.** AI-generated CAD mechanisms often look right in their rest pose and fail once they move:
- a link passes through the ground;
- a loop cannot close;
- a cam loses contact with its follower.

This tool is for mechanism designers and engineering students who must deliver a linkage, cam or arm that meets a motion spec. An LLM agent writes the CAD and joints. Optional deterministic solvers size the linkage, cam or arm to the requested motion. An independent verifier then drives the motion, checks loop closure, collisions, joint limits and the requested output motion, and sends structured feedback for a capped number of repair rounds. Every run ends with a verdict: **PASS**, **PASS – needs review**, or **FAIL**.

### 1. Set up (Windows or Linux)

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/).

| Step | Windows (PowerShell) | Linux / macOS |
|---|---|---|
| Install uv | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Install the project | `uv sync --group dev --extra gui` | `uv sync --group dev --extra gui` |
| Create your settings | `copy .env.example .env` | `cp .env.example .env` |
| Add your key | Put `OPENAI_API_KEY=...` in `.env` (only the live run needs it) | same |

`.env` is git-ignored. Never commit it. `.env.example` lists every setting the app reads.

**Windows note:** `libigl` publishes no Windows wheels, so the first `uv sync` compiles it. This needs the [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) ("Desktop development with C++") and takes about 10–25 minutes once; later syncs reuse the built wheel.

### 2. Offline demos (no API key, no cost)

```shell
uv run python examples/solvers/planar_linkage_synth.py --self-test
```
Expected: three lines (fourbar, slidercrank, fivebar), each `"status": "success"`. The four-bar line shows `"closure_max"` below `1e-6` (about `4e-13` on our machines).

```shell
uv run python examples/solvers/cam_mechanism_synth.py --self-test
```
Expected: four lines (translating, oscillating, flat, dual), each `"status": "success"` with `"contact_pass": true`. That is 4/4.

```shell
uv run python scripts/compile_example.py examples/hinged_box
```
Expected:
```text
verdict: PASS – needs review: USDZ output without a solver re-check or Chrono solve: motion was checked only by independent joint sweeps
run: runs/example-hinged_box
artifact: result/usdz/0000.usdz
view it: uv run articraft view runs/example-hinged_box
```
The box compiles and exports, so it passes. It is flagged for review because a plain USDZ build has no solver or Chrono check behind its motion. That is the rule doing its job. Running the command again fails because the run folder exists; delete `runs/example-hinged_box` first.

### Look at three recorded runs (no key, no cost)

The repo includes three finished runs in [docs/demo_runs/](docs/demo_runs), one per verdict:

```shell
uv run articraft view docs/demo_runs/pass_smoke_fourbar               # PASS
uv run articraft view docs/demo_runs/review_fourbar_baseline_recheck  # PASS – needs review
uv run articraft view docs/demo_runs/fail_slidercrank_full            # FAIL
uv run --extra gui articraft gui --output-dir docs/demo_runs          # all three in the desktop app
```

| Run | What it is |
|---|---|
| `pass_smoke_fourbar` | The [smoke run](docs/traces/SMOKE_RUN.md): passes after 5 compiles and 2 repair rounds |
| `review_fourbar_baseline_recheck` | A BASELINE run re-checked offline by the full verifier; cost, time and conversation come from the original run in its `original/` folder |
| `fail_slidercrank_full` | A FULL run stopped by the repair cap after 4 failed builds in a row |

### 3. One live run (paid; uses your key)

```shell
uv run articraft "A planar four-bar linkage: ground link 120 mm, crank 40 mm driven through a full 360 degree rotation, coupler 110 mm, rocker 90 mm. The coupler point should trace a closed loop. Parts must not collide anywhere in the cycle."
uv run articraft view runs/<run-id>
```
The run folder is printed at the end. It holds:
- `record.json`, with the verdict fields, cost, tokens, duration and repair rounds;
- `conversation.jsonl`, the full trace;
- `result/`, the exported model.

Set `ARTICRAFT_MAX_COST_USD=1.50` in `.env` to cap spend. Our recorded run is in [docs/traces/SMOKE_RUN.md](docs/traces/SMOKE_RUN.md).

The desktop app does the same with a form and run history: `uv run --extra gui articraft gui`.

### 4. Offline tests

```shell
uv run pytest -q -m "not live and not volume"
```
This makes no API calls. The live test (`-m live`) is the only paid test, and it skips when no key is set.

| Platform | Expected result |
|---|---|
| Windows 11 (our laptop) | 792 passed, 28 skipped |
| Linux (CI job mirrored in WSL Ubuntu) | 795 passed, 25 skipped |

The extra Windows skips are symlink tests that need Developer Mode, plus one Git Bash pid check. FreeCAD/Chrono tests skip on both without the native runtime.

### 5. What works where

| Feature | Windows | Linux / macOS |
|---|---|---|
| CLI, GUI, browser viewer | ✓ | ✓ |
| Planar, cam and serial-arm solvers | ✓ | ✓ |
| USDZ export and the verifier (closure, collisions along solved cycles, joint limits, target motion) | ✓ | ✓ |
| `exec_command` tool | ✓ (Git Bash if installed, else `cmd.exe`) | ✓ |
| FCStd export plus Chrono motion check | ✗ | ✓ with conda: [install_native.sh](Project_extra_tools/freecad_chrono/install_native.sh) |

### 6. Reading the verdict

| Verdict | Meaning |
|---|---|
| **PASS** | The verifier passed and found nothing a person must check. |
| **PASS – needs review** | It passed, but `review_reasons` lists something to look at: an overlap or separation diagnostic, an `allow_overlap` / `allow_isolated_part` declared by the generated code, a skipped sweep with no solved motion checked, or USDZ output with no solver or Chrono check. |
| **FAIL** | No verified artifact: the verifier failed, or the run hit the repair cap (default 3 failed compiles in a row), the cost cap, or the turn limit. The message names the last passing file, if any. |

The GUI, the viewer and the end of every CLI run show the same verdict panel: the badge, one plain-English line per reason, and the run's cost, duration, compile rounds and repair rounds.

<p align="center"><img alt="Verdict panel in the viewer for a run that needs review" src="docs/figures/verdict_viewer_review.png" width="85%"></p>

### 7. Documentation

- [User and success criteria](docs/USER_AND_SUCCESS.md): who it is for, thresholds, and the accept vs review rule
- [Architecture](docs/ARCHITECTURE.md): the flow, who decides what, and the tool contracts
- [Failure matrix](docs/FAILURE_MATRIX.md): realistic failures, expected vs actual, with test ids
- [Threat model](docs/THREAT_MODEL.md): what is untrusted, what is protected, and residual risk
- [Results: FULL vs BASELINE](docs/RESULTS.md): three frozen tasks, same model and budget, judged by the same verifier
- [Error analysis](docs/ERROR_ANALYSIS.md): why the FULL slider-crank run failed, the feedback fix, the joint-contact rule, and two before/after reruns
- [Smoke run trace](docs/traces/SMOKE_RUN.md): five compiles annotated, the difficult case with recovery
- [Agent design](docs/agent.md), [SDK guide](docs/sdk.md), [Providers](docs/providers.md), [Simulation](docs/simulation.md), [Repository guide](AGENTS.md)

---

## More features

### Revise a run

In the desktop app, select a completed run and click **Edit object**. From Python, pass `source_run=`:

```python
import articraft

result = articraft.generate("a desk lamp with a weighted base")
print(result.verdict)            # PASS, PASS – needs review: ..., or FAIL
revision = articraft.generate("widen the base", source_run=result.run_dir)
```

The revision copies the source into a new run; the original stays in history.

### Use a reference image

```shell
uv run articraft --image reference.png "reconstruct this desk lamp"
```

OpenAI, Anthropic, Gemini, and DeepSeek Flash accept reference images. OpenRouter accepts text only.

### Synthesize a mechanism to a motion spec

- **Planar linkage** (four-bar, slider-crank, five-bar): give a point path, a pose sequence, or prescribed joint motion. See the [planar synthesis reference](src/articraft/sdk/docs/common/43_planar_synthesis.md).
- **Disc cam**: give the follower motion law. See the [cam synthesis reference](src/articraft/sdk/docs/common/44_cam_synthesis.md).
- **Serial arm**: give the tip path, frame, units and tolerance. See the [trajectory reference](src/articraft/sdk/docs/common/42_trajectory_synthesis.md).

The compile step re-checks each solved result against the rebuilt geometry. For planar and cam runs it also checks for collisions along the solved cycle. Replay a saved trajectory with:

```shell
uv run articraft view runs/<run-id> --play-trajectory
```

### Export to FreeCAD and check motion in Chrono (Linux/macOS)

```shell
bash Project_extra_tools/freecad_chrono/install_native.sh
uv run articraft --artifact-format fcstd "<prompt>"
```

Assemblies with advanced mates export to `result/fcstd/` automatically. Chrono solves the motion and checks overlaps at every solved pose. See [Chrono viewer setup](Project_extra_tools/freecad_chrono/README.md#watch-an-sdk-export-in-chrono).

### Simulate a result

```shell
uv sync --group sim
uv run articraft simulate runs/<run-id>
```

See the [simulation guide](docs/simulation.md).

### Select a model provider

OpenAI (`gpt-6-luna`) is the default. Anthropic, Gemini, OpenRouter and DeepSeek also work; see the [provider guide](docs/providers.md).

### Develop

```shell
uv run pytest -q -m "not live and not volume"
uv run ruff check .
```

CI runs lint, type checks and the offline tests on Ubuntu, and the offline tests on Windows.

---

## Built on Articraft

This project extends [Articraft](https://github.com/mattzh72/articraft) by Matthew Zhou ([paper](https://arxiv.org/abs/2605.15187)), released under the [Apache 2.0 License](LICENSE).

Our additions:
- the planar, cam and serial-arm solvers;
- the solver re-check and collision checks along solved cycles in the verifier;
- FreeCAD/Chrono motion validation;
- the review verdict, plus the repair and cost caps;
- the desktop app;
- Windows support.

Team: Ahmad Jouni, Julia Issa, Suhaib Abu Raidah (AUB EECE 503P).
