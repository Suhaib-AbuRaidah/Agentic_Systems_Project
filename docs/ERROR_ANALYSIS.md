# Error analysis

## FULL slider-crank eval run: repair cap after 4 failed compiles

**Run:** `slidercrank_stroke` in FULL mode from the [frozen eval](RESULTS.md) on 2026-12-01. It is kept unchanged as evidence in [docs/demo_runs/fail_slidercrank_full/](demo_runs/fail_slidercrank_full/), with its trace in [docs/traces/eval/slidercrank_stroke-full/](traces/eval/slidercrank_stroke-full/). It ended at $0.144 and 870 s: "repair cap reached: 4 compiles failed in a row".

**The mechanism model was right.**
- **Prismatic joint:** `slider_guide` connects ground and the slider, in `planar_task.json` and the final `main.py`.
- **Planar solver:** the third solver call succeeded. It solved 65 waypoints, a full crank turn and a 49.9999 mm stroke.

**The feedback was the problem.**
- Every compile failed on "overlapping parts", and the feedback named the right parts each time.
- But the agent's collision test loops over 321 sampled poses (`cycle_clear_<a>_<b>_<pose>`), and the feedback printed one block per failing check.
- So each failing part pair became up to 321 almost identical blocks.

| Compile | Failing checks | Feedback size | What it reported |
|---|---|---|---|
| 1 | 1284 | 450,091 bytes (~112k tokens) | 4 pairs. 3 are faces exactly touching (overlap volume 0 to 6e-22 m³); 1 is real: a guide rail inside its shoe |
| 2 | 321 | 128,894 bytes (~32k tokens) | Guide hanger through the guide rail |
| 3 | 266 | 101,247 bytes (~25k tokens) | Guide hangers through the connecting rod |
| 4 | 469 | 185,854 bytes (~46k tokens) | Both of the above |

**How that sank the run:**
1. **Compile 1:** the feedback filled the context, so the agent's memory was summarised to make room (the "compaction" step). The summary says "No compile result or fresh artifact exists yet": the failure was lost.
2. **Compile 3:** after this compile the memory was summarised again. The summary recorded compile 2's rail/hanger overlap as "the latest compile", not compile 3's rod/hanger overlap.
3. **Compile 4:** the agent moved the hangers sideways to clear the rail, a problem it had already fixed. The rail overlap came back, the rod overlap stayed, and the repair cap stopped the run.

The agent did make a real geometry mistake: hangers placed across the rail and rod paths. But it never saw a correct, current failure list while repairing it.

**Fix (feedback rendering only):**
- In [src/articraft/compiler/feedback.py](../src/articraft/compiler/feedback.py), `merge_repeated_signals` combines failures that have the same kind on the same two shapes and whose check names differ only by a trailing pose index.
- Each such group becomes one entry: the worst pose's details, plus a line saying where in the cycle the overlap happens. For example: "Same finding in 321 checks (cycle_clear_ground_slider_\<pose\>) at poses 0-320: first pose 0, last pose 320, worst at pose 0".
- The failure counts in the summary, the repeat signature, the repair cap, verdicts and solver are unchanged.
- Tests: `test_a_pair_failing_at_every_pose_is_listed_once_with_where_it_fails` and `test_unrelated_overlaps_and_unindexed_checks_are_not_merged` in [tests/test_compiler_feedback.py](../tests/test_compiler_feedback.py).

### Before/after, offline (free)

[scripts/rerender_compile_feedback.py](../scripts/rerender_compile_feedback.py) re-renders a recorded compile with the current renderer:
- It parses the recorded text back into signals.
- It rebuilds each check name from the block's position. The renderer sorts by check name, and in compiles 1 and 2 every pair failed at all 321 poses, so the n-th block for a pair is pose n.
- With merging switched off, it reproduces the recorded text byte for byte before rendering with the merge.

| Recorded compile | Before | After |
|---|---|---|
| 1 | 450,091 bytes, ~112,522 tokens | 3,136 bytes, ~784 tokens |
| 2 | 128,894 bytes, ~32,223 tokens | 1,976 bytes, ~494 tokens |

Tokens are approximated as bytes / 4. After the merge, compile 1 is 4 failure entries instead of 1284. The one real overlap (rail in shoe) is the third entry, where before it came after 642 blocks of touching faces.

```shell
uv run python scripts/rerender_compile_feedback.py docs/demo_runs/fail_slidercrank_full/conversation.jsonl 1
```

### Before/after, paid rerun

One FULL rerun of the same frozen task on 2026-12-02, with the same settings ($1.50 cap, 30 min, same model and effort). It used [scripts/rerun_eval_task.py](../scripts/rerun_eval_task.py), which applies `run_eval.py`'s own final check. Raw entry: [benchmarks/eval_rerun_results.json](../benchmarks/eval_rerun_results.json). Trace: [docs/traces/eval_rerun/slidercrank_stroke-full/](traces/eval_rerun/slidercrank_stroke-full/).

| | Before (2026-12-01) | After (2026-12-02) |
|---|---|---|
| Final check | FAIL (repair cap) | **FAIL (repair cap)** |
| Compile feedback per compile | 101–450 KB | 0.5–3.3 KB |
| Compile feedback, all 4 compiles | 866 KB | 6.8 KB |
| Memory summarised (compactions) | 2 | 0 |
| Tokens | 6.30 M | 3.26 M |
| Duration | 870 s | 369 s |
| Cost | $0.144 | $0.060 |

**What the fix changed:**
- The feedback stayed small and the agent kept it in context, so nothing was lost or stale.
- Compile 3 reported one real overlap in a single merged entry: rod and slider plate, 2 mm deep, at all 121 poses, worst at pose 4.
- The agent fixed that overlap in its very next edit.

**Why the rerun still failed:**
1. **Two repair rounds went on Python mistakes**, not geometry. Compile 1: `record_metric()` called with an extra argument. Compile 2: it iterated over a `PhysicsState`.
2. **The last failure is faces exactly touching.** After the fix, the rod and the slider plate meet face to face: overlap volume 0, depth 8.7e-19 m. The agent's own `expect_no_collision` check counts that as a collision, so 116 of its 121 pose checks still failed. This is the same touching-faces behaviour as 3 of the 4 pairs in the original compile 1.

The model itself was right again: a prismatic slider joint and a successful planar solve (`synthesize_planar_mechanism`).

**Conclusion:** the feedback fix removed the failure mode it targeted: oversized feedback, compaction and stale repairs. It did not turn this task into a pass. The next blocker is that touching faces count as a collision in the agent's own checks. That is a verifier strictness question, left unchanged here on purpose. n = 1 run each, so this is not a statistical claim.

### Rerun 2: after the joint-contact rule (2026-12-02)

**Change:** `expect_no_collision` and `expect_no_collision_at_poses` now pass faces that only touch between two parts connected directly by a joint.
- "Only touch" means the solid the two shapes share is at most 1 µm thick on average: overlap volume ≤ 1e-6 m × contact area, the area being half that solid's surface.
- Why 1 µm: it is the SDK's contact tolerance. It sits about 100× above the float32 rounding of the boolean at 0.1 m, and 500× below a 0.5 mm penetration.
- A fixed volume cutoff does not scale with face size.
- Any deeper overlap, contact between parts that no joint connects, and open meshes still fail.
- Each allowed pair appears once in the feedback as a NOTE, not a failure.
- Tests: three cases in [tests/test_testing_sdk.py](../tests/test_testing_sdk.py): slider touching its guide passes; the same contact without a joint fails; 0.5 mm penetration on the jointed pair fails.

**Offline re-check first (free).** [scripts/recheck_eval_runs.py](../scripts/recheck_eval_runs.py) recompiled every eval run with the verifier before and after the change:

| Run | Before | After | Why |
|---|---|---|---|
| fourbar_swing FULL / BASELINE | PASS / PASS – needs review | same | no joint contact |
| cam_lift FULL / BASELINE | PASS / PASS – needs review | same | no joint contact |
| slidercrank_stroke BASELINE | PASS – needs review | same | no joint contact |
| slidercrank_stroke FULL (frozen) | FAIL | **FAIL** | 2 of 148 failing rod/slider poses were touching at `rod_slider_pin` (3.5e-14 m³) and now pass; 146 are real penetration |
| slidercrank_stroke FULL, Rerun 1 | FAIL | **PASS – needs review** | its only failure was rod/slider touching at `rod_slider_pin` (116 checks, 3.7e-22 m³). Review reasons: its own `allow_isolated_part` declarations. Stroke 50.00 mm |

The [verdict regression gate](../tests/test_verdict_regression.py) shows the same 146-for-148 change on the committed copy of the frozen run, and nothing else.

**Paid rerun.** One FULL rerun of the frozen task with the same settings and final check as before. Raw entry: the second item in [benchmarks/eval_rerun_results.json](../benchmarks/eval_rerun_results.json). Trace: [docs/traces/eval_rerun2/slidercrank_stroke-full/](traces/eval_rerun2/slidercrank_stroke-full/).

| | Original (2026-12-01) | Rerun 1 (feedback fix) | Rerun 2 (+ joint contact) |
|---|---|---|---|
| Final check | FAIL (repair cap) | FAIL (repair cap) | **PASS** |
| Measured stroke | – | – | 50.00 mm (target 50 ± 1 mm) |
| Compiles / repair rounds | 4 / 3 | 4 / 3 | 3 / 2 |
| Compile feedback, all compiles | 866 KB | 6.8 KB | 8.2 KB |
| Compactions | 2 | 0 | 0 |
| Tokens | 6.30 M | 3.26 M | 7.75 M |
| Duration | 870 s | 369 s | 1118 s |
| Cost | $0.144 | $0.060 | $0.120 |

**What happened:**
- Compiles 1 and 2 failed on mesh health, because some shapes were two separate solids. In compile 1 these were the twin guide rails (built as one shape) and the crank and rod pins; in compile 2, only the rails. Compile 3 passed.
- From compile 1, three jointed pairs were reported as joint contact (NOTE), at all 121 poses: crank/ground at `crank_pivot`, ground/slider at `slider_guide`, rod/slider at `rod_slider_pin`.
- With the verifier before the change, the same final design fails 363 checks (3 pairs × 121 poses), all of them this contact. On this run, the rule is what turned FAIL into PASS.

**What the allowed contact actually is:**
- rod/slider: faces touching exactly, 3.6e-23 m³ (float noise).
- crank/ground and ground/slider: zero-clearance cylinder fits. The pivot shaft has the same radius as its hole, and so do the 4 mm rails and their bores.
- Meshing both cylinders at 0.5 mm tolerance leaves thin slivers between their facets: 126 per cylinder, 7.4e-11 and 2.1e-10 m³ in total.
- Their mean thickness is 0.70 µm and 0.51 µm, which is within the 1 µm rule. At the crank pivot the deepest point reaches 1.4 µm.
- So the rule allows these because it averages. A limit on local depth instead would fail them, although on paper they are exact contact.

**Limits:** n = 1 run. The agent built a different design from Rerun 1, so the cost, token and time changes are not caused by the rule. Rerun 2 spent most of its time before its first compile, which came at event 131 of 153. Spend for this rerun: $0.120.

## Fresh variant after fix (2026-12-02)

**Task:** a new slider-crank, written into [benchmarks/variant_tasks.json](../benchmarks/variant_tasks.json) and committed (`84ad79a`) before the run: crank 30 mm, rod 100 mm, stroke 60 ± 1 mm, no collisions in the cycle. Same settings and final check as the frozen batch. It ran in FULL mode with both fixes: merged compile feedback and the joint-contact rule. Raw entry: [benchmarks/variant_results.json](../benchmarks/variant_results.json). Trace: [docs/traces/eval_variant/slidercrank_variant-full/](traces/eval_variant/slidercrank_variant-full/).

**Result: FAIL**, repair cap after 4 failed compiles. 254 s, 2.10 M tokens, $0.044.

| Compile | Failure | Feedback |
|---|---|---|
| 1 | `KeyError: 'joint_coordinates'` in `run_tests` | 437 bytes |
| 2 | `KeyError: 'body_local_dimensions'` in `run_tests` | 445 bytes |
| 3 | `KeyError: 'joint_coordinates'` again | 595 bytes |
| 4 | 279 failures: guide rail in carriage shoe (241 of 241 poses), crank spindle through the rod (37 poses), and the agent's summary check over both | 94,861 bytes |

**Why it failed:**
1. **Three of four compiles were spent on Python errors, so geometry was never checked.**
   - The agent's tests read two values from the planar solver's `result.json` at the wrong level each time. `joint_coordinates` is under `motion`; `body_local_dimensions` is at the top.
   - Compile 1: both read at the top level. Compile 2: both moved under `mechanism`. Compile 3: both moved back to the top level, repeating compile 1's error.
   - Between compiles 2 and 3 it printed the file's top-level keys, but not the keys under `motion`. Compile 4 finally read each value from the right place.
   - This is the same failure type as Rerun 1's first two rounds.
2. **The first geometry check found two real overlaps:**
   - The ground's `near_guide_rail` runs 9 mm deep into the slider's `near_carriage_shoe` at every pose. The two parts are jointed, but this is penetration, not contact.
   - The `fixed_crank_spindle` passes through the connecting rod. No joint connects ground and rod.
   - The repair cap stopped the run right after this first geometry feedback.

The model itself was right: prismatic slider joint and a successful planar solve. The joint-contact rule was active; it reported three jointed pairs as touching (NOTE) and did not hide either overlap.

**A gap this run exposed in the feedback fix:**
- Compile 4's feedback was 95 KB, because the merge from the first fix did not apply.
- The merge recognises a pose index only at the end of a check name (`cycle_clear_ground_slider_017`). This agent put it in the middle (`cycle_clearance_017_ground_slider`).
- 278 of the 279 blocks are two part pairs, so they would collapse to two entries if the merge recognised the index anywhere in the name.
- It did not decide this run: no compaction happened, and the cap was already reached.

**Fixed afterwards (free, no paid run).**
- `merge_repeated_signals` now finds the pose number anywhere in the check name: the one number that varies across a group of otherwise identical names. Names that differ in more than one number are not merged.
- Tests cover a trailing pose (`cycle_clear_ground_slider_017`), a pose in the middle (`cycle_clearance_017_ground_slider`), names with other fixed numbers, and the ambiguous case.
- [scripts/recompile_feedback.py](../scripts/recompile_feedback.py) recompiled the run's final workspace offline. That workspace is compile 4 exactly: the run stopped right after it.
- The unmerged rendering matched the recorded feedback byte for byte. Then:

| Variant compile 4 | Before | After |
|---|---|---|
| Feedback | 94,861 bytes, ~23,715 tokens | 4,394 bytes, ~1,098 tokens |
| Failure entries | 279 | 3: rail in shoe ("241 checks ... at poses 0-240"), spindle through rod ("37 checks ... at poses 102-138, worst at pose 104"), and the summary check |

```shell
uv run python scripts/recompile_feedback.py runs/eval_variant/full/<run> 4
```

The run folder is not committed. The trace is in [docs/traces/eval_variant/](traces/eval_variant/).

Correction: the variant and Rerun 2 feedback sizes above were first measured on the JSON-escaped trace text, where each newline counts as two bytes. They now use the recorded text, like the earlier entries.

**Conclusion:** on a fresh variant the fixes did not produce a pass. The leading cause is no longer feedback size or joint contact. It is Python API mistakes in the agent's own tests, which use up the repair rounds before geometry is checked. n = 1. Spend for this run: $0.044.

## Remaining failure classes

Every failed compile in the 10 distinct runs so far: the 6 frozen eval runs, the smoke run, Rerun 1, Rerun 2 and the fresh variant. The demo runs are copies of these. That is 25 failed compiles, and each falls into exactly one class.

| Class | Failed compiles | Runs | Where |
|---|---|---|---|
| Real geometry overlap | 8 | 5 | Frozen slider-crank FULL 1–4 (rails and hangers through the rail, shoe and rod); cam FULL 1 (rail 8.7 mm into a bearing stay); smoke 3 (pins 11 µm larger than their holes); Rerun 1 compile 3 (rod 2 mm into the slider plate); variant 4 (rail 9 mm into the shoe, spindle through the rod) |
| Agent reads the solver's `result.json` at the wrong level (`KeyError`) | 3 | 1 | Variant 1–3 |
| Mesh error: one shape made of several solids | 2 | 1 | Rerun 2 compiles 1–2 |
| Other Python or SDK API mistakes in the agent's code | 8 | 6 | `record_metric()` with an extra argument (fourbar FULL 1, Rerun 1 compile 1); iterating a `PhysicsState` (Rerun 1 compile 2); `ResolvedJoint.name` (fourbar BASELINE 1, smoke 1); pose outside joint limits (slider-crank BASELINE 1); articulation setup (cam BASELINE 2–3) |
| Agent's own target test fails | 2 | 1 | Fourbar FULL 2–3 (rocker pivot axis) |
| FCStd motion check | 1 | 1 | Cam BASELINE 1 |
| Faces touching at a joint, as the only failure | 1 | 1 | Rerun 1 compile 4. The joint-contact rule now passes this; 3 of the 4 pairs in frozen slider-crank FULL compile 1 were also touching, next to a real overlap |

**Reading the table:**
- Oversized feedback and touching faces are fixed.
- What still fails runs is the agent's own code, 11 compiles: the `KeyError`s plus the other API mistakes. These use up repair rounds before geometry is checked.
- After that come real overlaps, which the verifier should keep failing, and multi-solid shapes.
- n is small (25 compiles, 10 runs), so the counts show where to look next. They are not rates.
