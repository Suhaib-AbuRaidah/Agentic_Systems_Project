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
