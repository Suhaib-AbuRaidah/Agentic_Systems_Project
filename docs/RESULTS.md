# Results: FULL vs BASELINE on three frozen tasks

**Question.** On the same tasks, model and budget, does our system beat plain Articraft behaviour? Our system is the solvers, the cycle collision check, `needs_review`, and the repair cap.

**Setup:**
- **Tasks:** written and committed before any run ([benchmarks/tasks.json](../benchmarks/tasks.json), commit `d260a67`). Selection rule: one prompt per mechanism family the solvers cover (four-bar, slider-crank, disc cam), dimensions checked by hand, none equal to the smoke run.
- **Shared settings:** `gpt-6-luna`, medium effort, `max_turns` 100, $1.50 cap per run, $5 batch budget, 30 min per run, one run per task per config, no retries.
- **Configs:**
  - **FULL** is `ARTICRAFT_MODE=full`.
  - **BASELINE** is `ARTICRAFT_MODE=baseline`: the same agent without synthesis tools, the cycle collision check, `needs_review` or the repair cap ([tests/test_baseline_mode.py](../tests/test_baseline_mode.py) checks each part is off).
- **Script:** [scripts/run_eval.py](../scripts/run_eval.py); raw results in [benchmarks/eval_results.json](../benchmarks/eval_results.json).
- **Run on:** 2026-12-01, Windows 11 laptop; the FULL and BASELINE runs of each task ran side by side.

**Final check (same rules for both).**
1. Every run's final workspace was recompiled offline with the FULL verifier.
2. Each task's number was then measured from the solver result that the verifier had just re-checked against the rebuilt geometry.
3. A measured value outside tolerance means FAIL.
4. With no solved motion to measure, the condition is "not demonstrated" and a PASS becomes "PASS – needs review".

"Run claimed" is what the run itself reported under its own config.

## Results

| Task | Config | Run claimed | Final check | Reasons | Repair rounds | Duration | Cost |
|---|---|---|---|---|---|---|---|
| fourbar_swing | FULL | PASS | **PASS** [trace](traces/eval/fourbar_swing-full/) | Rocker swing measured 51.76° (target 51.8 ± 2°); crank covers a full turn | 3 | 455 s | $0.044 |
| fourbar_swing | BASELINE | PASS | **PASS – needs review** [trace](traces/eval/fourbar_swing-baseline/) | The generated code allowed isolated parts (crank, coupler, rocker); USDZ with no solver re-check or Chrono solve; numeric condition not demonstrated (no solved motion) | 1 | 329 s | $0.043 |
| slidercrank_stroke | FULL | FAIL | **FAIL** [trace](traces/eval/slidercrank_stroke-full/) | Repair cap reached after 4 failed compiles in a row; in the final check the agent's own per-pose collision test (`cycle_clear_ground_slider_000`) still fails: `left_linear_guide_rail` hits `left_guide_hanger_front` | 3 | 870 s | $0.144 |
| slidercrank_stroke | BASELINE | PASS | **PASS – needs review** [trace](traces/eval/slidercrank_stroke-baseline/) | USDZ with no solver re-check or Chrono solve; numeric condition not demonstrated (no solved motion) | 1 | 392 s | $0.053 |
| cam_lift | FULL | PASS | **PASS** [trace](traces/eval/cam_lift-full/) | Follower lift measured 11.96 mm (target 12.0 ± 0.5 mm); cam covers a full turn | 1 | 722 s | $0.246 |
| cam_lift | BASELINE | PASS | **PASS – needs review** [trace](traces/eval/cam_lift-baseline/) | USDZ with no solver re-check or Chrono solve; numeric condition not demonstrated (no solved motion) | 3 | 537 s | $0.068 |

| Config | Final PASS | PASS – needs review | FAIL | Total cost | Cost per passing design (failed runs included) | Median duration |
|---|---|---|---|---|---|---|
| FULL | 2/3 | 0 | 1 | $0.434 | $0.217 | 722 s |
| BASELINE | 0/3 | 3 | 0 | $0.165 | no passing design | 392 s |

**Total spend for the batch: $0.599** (6 runs). The final check made no paid calls.

## What the difference shows

- **Every baseline run claimed PASS, but none could show the motion the prompt asked for.** Without a solved motion, nothing measured the rocker swing, the stroke or the lift, or checked collisions along the cycle. The FULL rules therefore send all three to human review, and one of them had also whitelisted its own isolated parts.
- **FULL passed two of three with the numbers verified** (51.76° and 11.96 mm, both within tolerance).
- **FULL failed the third honestly.** Its own collision checks kept finding the slider's guide hanger hitting the rail, and the repair cap stopped it at $0.144 instead of letting it run on.
- **FULL costs more and takes longer** (median 722 s against 392 s; $0.434 against $0.165 in total), because it calls solvers and runs more checks. What the extra cost buys is a verified design ($0.217 per verified pass) instead of an unverified one.

**Limits:**
- n = 3 tasks, 1 run each, one model and provider, one machine. This is no statistical claim.
- "Not demonstrated" is not "wrong": the baseline geometry may be correct, but nothing in the run shows it.
- The baseline agent could still read the synthesis docs: 1–2 reads per run, but no attempt to call the hidden tools.

## Follow-up: slider-crank FULL after the feedback fix

The FULL slider-crank failure above was traced to the compile feedback, not the mechanism. Each compile repeated the same collision once per pose, up to 450 KB per compile. That forced the agent's memory to be summarised mid-repair, and the summaries lost or mixed up the latest failure. Full analysis: [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

After the fix (one entry per part pair, with the poses it fails at), one rerun of the same task with the same settings gave:

| slidercrank_stroke, FULL | Final check | Feedback, 4 compiles | Compactions | Tokens | Duration | Cost |
|---|---|---|---|---|---|---|
| Before (table above) | FAIL | 866 KB | 2 | 6.30 M | 870 s | $0.144 |
| After ([trace](traces/eval_rerun/slidercrank_stroke-full/)) | **FAIL** | 6.8 KB | 0 | 3.26 M | 369 s | $0.060 |

The agent now saw and fixed its real overlap in one round, but it still hit the repair cap:
- two rounds went on Python API mistakes;
- the final rod/slider faces touch exactly (zero overlap volume), which its own `expect_no_collision` check counts as a collision.

The frozen results table above is unchanged. Spend for this rerun: $0.060.

## Rerun 2: slider-crank FULL after the joint-contact rule

Rerun 1 failed only because touching faces at a joint counted as a collision. The agent's `expect_no_collision` checks now allow faces that only touch between two parts a joint connects directly. "Only touch" means an overlap at most 1 µm thick on average. Deeper overlap, and contact between unconnected parts, still fail. Details: [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md#rerun-2-after-the-joint-contact-rule-2026-12-02).

| slidercrank_stroke, FULL | Final check | Compiles | Feedback | Compactions | Tokens | Duration | Cost |
|---|---|---|---|---|---|---|---|
| Original (table above) | FAIL | 4 | 866 KB | 2 | 6.30 M | 870 s | $0.144 |
| Rerun 1 (feedback fix) | FAIL | 4 | 6.8 KB | 0 | 3.26 M | 369 s | $0.060 |
| Rerun 2 ([trace](traces/eval_rerun2/slidercrank_stroke-full/)) | **PASS** (stroke 50.00 mm) | 3 | 8.2 KB | 0 | 7.75 M | 1118 s | $0.120 |

- Rerun 2's final design would fail 363 checks with the earlier verifier, all of them joint contact. Two of those contacts are zero-clearance cylinder fits whose meshed facets overlap by 0.5–0.7 µm on average.
- Re-checked offline with the new rule, the six frozen runs keep their verdicts. Rerun 1 would now be "PASS – needs review" because of its own isolated-part allowances.

The frozen results table above is unchanged. n = 1. Spend for this rerun: $0.120.

## Fresh variant after fix

A new slider-crank task, written into [benchmarks/variant_tasks.json](../benchmarks/variant_tasks.json) and committed before the run: crank 30 mm, rod 100 mm, stroke 60 ± 1 mm, no collisions. One FULL run with both fixes and the same settings and final check. Details: [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md#fresh-variant-after-fix-2026-12-02).

| slidercrank_variant, FULL | Final check | Compiles | Feedback | Compactions | Tokens | Duration | Cost |
|---|---|---|---|---|---|---|---|
| Fresh variant ([trace](traces/eval_variant/slidercrank_variant-full/)) | **FAIL** (repair cap) | 4 | 96 KB | 0 | 2.10 M | 254 s | $0.044 |

- Compiles 1–3 failed on `KeyError`s: the agent guessed the solver's result file layout wrong in its own tests.
- Compile 4 found two real overlaps: the guide rail 9 mm into the carriage shoe, and the crank spindle through the rod. The cap then stopped the run.
- Compile 4's feedback was 95 KB, because the agent put the pose number in the middle of its check names, where the merge did not look. The merge now finds the number anywhere in the name; re-rendered offline, compile 4 drops to 4.4 KB.

n = 1. Spend for this run: $0.044.

## How to reproduce

```shell
uv run python scripts/run_eval.py run      # paid: 6 runs, about $0.60 at these settings
uv run python scripts/run_eval.py check    # offline: FULL re-verification + measurement
uv run python scripts/run_eval.py report   # prints the table above
```

**Measurement note:**
- The swing, stroke or lift is the range of the relevant ground joint over the solved samples.
- The driver counts as a full turn when its range plus one waypoint step reaches 359°. This lets a turn sampled without repeating its endpoint count.
