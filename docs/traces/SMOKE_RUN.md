# Smoke run (the single paid run)

1. **Asked:** a planar four-bar (ground 120 mm, crank 40 mm turning a full 360°, coupler 110 mm, rocker 90 mm) whose coupler point traces a closed loop, with no collisions anywhere in the cycle.
2. **What the agent did:** read the SDK docs, called `synthesize_planar_mechanism` (success, 8.7 s), and wrote `main.py` from the solved linkage. It then compiled 5 times:
   - compile 1 failed: a runtime error in its own test code;
   - compile 2 passed;
   - while refining, compile 3 failed: its own cycle checks found the coupler pin overlapping the rocker arm;
   - compiles 4 and 5 passed.
3. **What the verifier said** on the final build:
   - the planar re-check passed over 361 rebuilt states (waypoint error 2.8e-17 m);
   - 23 sampled cycle states were collision-checked with no overlap;
   - no allowances were declared;
   - one non-blocking warning: links do not touch their pins (0.1 mm clearance).
4. **Final result:** **PASS** (`needs_review=false`, `review_reasons=[]`). 5 compiles, 2 repair rounds, 822 s. Artifact `result/usdz/0003.usdz`.
5. **Cost:** $0.128 on `gpt-6-luna`, medium effort, with a $1.50 cap. 4.73 M tokens: 4.15 M cached input, 0.55 M cache writes, 35 k output.

## Compile by compile (the difficult case with recovery)

Before the first compile, the agent read the planar synthesis docs and wrote `planar_task.json`. It ran `synthesize_planar_mechanism` (success in 8.7 s), built `main.py` from the solved result, and rendered and viewed preview images. In `run_tests()` it wrote its own per-pose check: `expect_no_collision` between parts at every state from `planar_motion_states(...)`.

| # | Result | What failed | Feedback the verifier sent | What the agent changed |
|---|---|---|---|---|
| 1 | **FAIL** | A runtime error in the agent's own test code: `AttributeError: 'ResolvedJoint' object has no attribute 'name'` at `main.py:131` | `[compile_runtime]` with the file and line, and "Fix the compile or runtime error first. Geometry checks are blocked until the script runs." | One-line fix: `joint.name` → `joint.joint.name` |
| 2 | PASS (warning) | Nothing blocking. Warning: links "physically disconnected from the root", because each pin had 1.4 mm clearance in its hole (`PIN_RADIUS = 0.0031`, `HOLE_RADIUS = 0.0045`) | `[isolated_part]` warning naming each floating link and its gap | Tried to remove the warning by making the pins fill the holes exactly: `PIN_RADIUS = HOLE_RADIUS` |
| 3 | **FAIL** | Zero clearance made the pin and the rocker plate intersect at every sampled pose: **1443** blocking overlaps (the agent's per-pose checks), pair `coupler_rocker_pin` / `rocker_arm` | `[real_overlap]` per failure, with the part pair, shape names, overlap depth and volume, and the contact position | Added running clearance with a comment explaining it: `PIN_RADIUS = HOLE_RADIUS - 0.0005` (0.5 mm) |
| 4 | PASS (warning) | Nothing blocking; the isolated-part warning is back, with smaller gaps | Same warning | Reduced the clearance to 0.1 mm: `PIN_RADIUS = HOLE_RADIUS - 0.0001` |
| 5 | **PASS** (warning) | Nothing blocking. Planar re-check over 361 states, error 2.8e-17 m. The verifier's own 23-state cycle check found no overlap. Warning: links clear their pins by 0.1 mm | Same warning | None. Final message, run ends as PASS |

**What this shows:**
- **Compile 1:** feedback naming the file and line got a one-edit fix.
- **Compile 3:** the agent "fixed" a warning in a way that broke the mechanism. The collision checks along the motion caught it at once, and the overlap details (pair, shapes, depth) led straight to the right fix: running clearance.
- **Repair rounds:** the run used 2 (compiles 2 and 4 each came right after a failure), under the cap of 3.
- **Kept version:** had the failures continued to four in a row, the run would have stopped with "Kept the last passing version" pointing at compile 2's file.

## Details

| Field | Value |
|---|---|
| Date | 2026-12-01, Windows 11 laptop, branch `product-polish` |
| Command | `ARTICRAFT_MAX_COST_USD=1.50 uv run articraft "<prompt above>"` |
| Settings | `ARTICRAFT_PROVIDER=openai`, `ARTICRAFT_MODEL=gpt-6-luna`, `ARTICRAFT_REASONING_EFFORT=medium` |
| Run folder (local, not committed) | `runs/20261201-172525-a-planar-four-bar-linkage-ground-link-120-mm-cra/` |
| Reopen | `uv run articraft view runs/20261201-172525-a-planar-four-bar-linkage-ground-link-120-mm-cra --play-trajectory` |

**Files here:**
- [smoke_run/record.json](smoke_run/record.json): the run record.
- [smoke_run/conversation.jsonl](smoke_run/conversation.jsonl): the full trace of every model message and tool result. Both files were checked: they contain no API key.
- [smoke_run/main.py](smoke_run/main.py): the final generated code, kept verbatim.
- [smoke_run/linkage_cycle.png](smoke_run/linkage_cycle.png): the agent's own five-pose preview.

**How the cycle check was confirmed.** The compact signals the model sees do not list each check. So we recompiled a copy of the final workspace offline, with no model call. The test report listed 23 `Cycle overlap at cycle state N` checks, the four planar checks (`planar synthesis accepted`, `planar waypoint position`, `planar waypoint orientation`, `planar loop motion`), no authored allowances, and one `isolated_part` diagnostic.

**Caveats:**
- This is one run on one prompt: evidence that the loop works end to end, not a success rate.
- The `isolated_part` warning is outside the review rules, so the verdict is PASS. A reviewer might still want to see the pin clearances. See [USER_AND_SUCCESS.md](../USER_AND_SUCCESS.md).
