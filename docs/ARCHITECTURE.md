# Architecture

This page shows how one request becomes a checked mechanism. It names the code that owns each step.

## The flow

```text
request ──► agent loop ──► tools / solvers ──► compile + verifier ──► feedback ──► output
 (CLI,       (LLM turn,      (write main.py,     (separate process:       (signals    (record.json,
  GUI,        tool calls)     synthesize_*)       build, check, export)    to LLM)     USDZ/FCStd,
  API)            ▲                                                          │         PASS / review / FAIL)
                  └──────────────── repair round (capped) ◄──────────────────┘
```

1. **Request.** `uv run articraft "<prompt>"` ([app.py](../src/articraft/app.py)), the GUI ([gui.py](../src/articraft/gui.py)) or `articraft.generate()` ([api.py](../src/articraft/api.py)). Each one builds a model adapter, a `LocalWorkspace` and an `Agent`.
2. **Agent loop** ([agent/harness.py](../src/articraft/agent/harness.py)). Each turn sends the conversation to the LLM and runs the tool calls it returns. The loop ends when:
   - a fresh compile has passed and the model sends a final message;
   - the run hits a limit (see "Limits" below).
3. **Tools and solvers** ([agent/tools/](../src/articraft/agent/tools)). The LLM writes `main.py`. For motion targets it can call a deterministic solver, which runs in its own process and saves a result that the verifier later re-checks.
4. **Compile and verifier** ([compiler/worker.py](../src/articraft/compiler/worker.py)). Runs in a new Python process with API keys removed. It does the following:
   - builds the model and runs the authored `run_tests()`;
   - runs the baseline checks: model validity, mesh health, isolated parts, overlaps in the reference pose, and an articulation sweep;
   - re-checks overlaps along the solved planar/cam cycle;
   - re-checks the solver target against the rebuilt geometry;
   - for FCStd output, solves the motion in Chrono and checks overlaps at every solved pose;
   - exports the artifact.
5. **Feedback** ([compiler/feedback.py](../src/articraft/compiler/feedback.py)). The model sees a compact `<compile_signals>` block. Guidance escalates when the same failure repeats.
6. **Output.** `runs/<id>/` holds `record.json`, `conversation.jsonl`, `workspace/main.py` and `result/`. The record carries:
   - `status`, `needs_review`, `review_reasons`;
   - `attempts` (compiles), `repair_rounds`, `duration`, `cost`, `token_usage`.

## Who decides what

| Decision | LLM decides | Code enforces | Human approves |
|---|---|---|---|
| Mechanism type, part shapes, dimensions not fixed by the prompt | ✓ | | |
| Whether to call a solver, and the task JSON it gets | ✓ | Schema and path checks in each `synthesize_*` tool | |
| Solver result (dimensions, joint motion) | | ✓ Deterministic solver; result digest tied to the task file | |
| Whether the build passes | | ✓ Verifier in a separate process; blocking failures stop export | |
| Intentional overlaps or isolated parts (`allow_overlap`, `allow_isolated_part`) | ✓ (may declare) | ✓ Recorded and copied into `review_reasons` | ✓ Must look before trusting the part |
| How to repair after a failed compile | ✓ | ✓ Capped at `ARTICRAFT_MAX_REPAIR_ROUNDS` (default 3) consecutive failures | |
| Spend | | ✓ `ARTICRAFT_MAX_COST_USD` stops the run | ✓ Sets the cap |
| Accepting a `PASS – needs review` result | | | ✓ |
| Running the live model at all (API key in `.env`) | | | ✓ |

## Tools (input → output)

| Tool | Input | Output | Code |
|---|---|---|---|
| `read` | `path` (workspace or `docs/sdk/...`), optional `offset`, `limit` | Line-numbered text | [read.py](../src/articraft/agent/tools/read.py) |
| `view_image` | `path` to a workspace image or SDK figure | The image as model input | [view_image.py](../src/articraft/agent/tools/view_image.py) |
| `write` | `path`, `content` (workspace only) | Confirmation; parent folders are created | [write.py](../src/articraft/agent/tools/write.py) |
| `edit` | `path`, list of exact `old_text`→`new_text` | All edits apply, or none and an error | [edit.py](../src/articraft/agent/tools/edit.py) |
| `exec_command` | `command`, optional `cwd` (in workspace), `yield_time_ms`, `timeout`, `shell`, `login` | stdout/stderr, return code, or a `session_id` if still running | [exec_command.py](../src/articraft/agent/tools/exec_command.py), [_exec.py](../src/articraft/agent/tools/_exec.py) |
| `write_stdin` | `session_id`, optional `chars` (empty = poll) | New output; `running` flag | [write_stdin.py](../src/articraft/agent/tools/write_stdin.py) |
| `compile` | none | `status` + one `<compile_signals>` block | [compile.py](../src/articraft/agent/tools/compile.py) |
| `synthesize_trajectory` | `task_path` (serial-arm task JSON + URDF), optional `timeout_seconds` | Optimized dimensions, joint path, dense-check errors; result saved for compile | [synthesize_trajectory.py](../src/articraft/agent/tools/synthesize_trajectory.py) |
| `synthesize_planar_mechanism` | `task_path` (planar task JSON, metres/radians) | Fitted geometry, motion, validation; result saved for compile | [synthesize_planar_mechanism.py](../src/articraft/agent/tools/synthesize_planar_mechanism.py) |
| `synthesize_cam_mechanism` | `task_path` (cam task JSON) | Fitted mechanism plus cam profile, contact validation | [synthesize_cam_mechanism.py](../src/articraft/agent/tools/synthesize_cam_mechanism.py) |

The compile worker contract is `main.py` defining `object_model` (a `RigidBodyAssembly`) and `run_tests() -> TestReport`. See [agent.md](agent.md).

## State

- **Per run:** everything lives in `runs/<id>/`. Nothing is shared between runs except the read-only SDK docs.
- **Per turn:** the conversation in memory is the model's working memory. Long runs are summarized when the context window fills ([compaction.py](../src/articraft/agent/compaction.py)).
- **Freshness:** a compile result counts only while the workspace digest still matches ([tools/_core.py](../src/articraft/agent/tools/_core.py), `workspace_digest`). A solver result counts only while its task file digest matches.
- **Revisions:** "Edit object" in the GUI, or `source_run=`, copies a past workspace into a new run. The old run is never changed.

## Limits

| Limit | Setting | Default |
|---|---|---|
| Turns | `ARTICRAFT_MAX_TURNS` | 100 |
| Consecutive failed compiles before stopping | `ARTICRAFT_MAX_REPAIR_ROUNDS` | 3 |
| Spend per run (USD) | `ARTICRAFT_MAX_COST_USD` | unset (no cap) |
| One compile | `ARTICRAFT_COMPILE_TIMEOUT_SECONDS` | 900 s |
| Empty model replies in a row | fixed | 3 |

When a repair or cost limit stops a run, the record says why and points at the last passing version, if one exists.
