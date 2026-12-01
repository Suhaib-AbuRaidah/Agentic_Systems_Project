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
