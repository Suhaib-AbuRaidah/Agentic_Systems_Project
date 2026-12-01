# Who it is for, and what counts as success

## The user and the task

**User:** a mechanism designer, or an engineering student in a design or kinematics course. They must deliver a mechanism that meets a motion spec, for example:

- a four-bar whose coupler point traces a given loop;
- a disc cam that gives a follower a rise-dwell-return law;
- a serial arm whose tip follows a path within a tolerance.

The deliverable is CAD with working joints, not a sketch.

**Current practice:**
1. Size the links by hand or with a synthesis tool or spreadsheet.
2. Model the parts in CAD.
3. Add joints.
4. Animate the mechanism.
5. Find that the parts collide at some angle, or that the loop cannot close.
6. Go back to step 1.

**What it costs:**
- **Time.** Each loop through this is hours of CAD time, and collisions often show up only late, at a pose nobody animated.
- **Risk.** A text-to-CAD agent cuts the modelling time but adds a new risk: its mechanisms *look* right in the reference pose and fail when they move. Examples are a link passing through the ground, a loop that does not close, or a cam that loses contact.

**What this product adds:** the agent writes the CAD and joints. An independent, deterministic verifier then drives the motion and checks closure, collisions, joint limits and the requested output motion. Failures go back to the agent as structured feedback, for a few capped repair rounds. The user gets a verdict, not just a file.

## Acceptance thresholds already in code

| Check | Threshold | Where | Why this value |
|---|---|---|---|
| Planar path / pose (agent path) | 0.001 m position, 0.05 rad yaw | [planar_synthesis_worker.py](../src/articraft/agent/workspace/planar_synthesis_worker.py) (`trajectory_tolerance`), [planar.py](../src/articraft/sdk/planar.py) `verify_planar_motion` | 1 mm is the size of a hand-finished or 3D-printed tolerance at desk scale |
| Planar loop closure / drive tracking | 1e-6 (agent path) | planar_synthesis_worker.py | Closure must hold to solver precision; any visible gap means the wrong assembly branch |
| Serial-arm tip path | 3 % of the target bounding-box diagonal unless the prompt gives a tolerance | [_synthesis.py](../src/articraft/sdk/_synthesis.py) (`position_tolerance_ratio`) | Scales with the task when the user gives no number; an explicit tolerance always overrides it |
| Cam follower path | 1 mm; closure 0.001 mm | [_cam_synthesis.py](../src/articraft/sdk/_cam_synthesis.py) | Same desk-scale tolerance; the roller must stay on the profile |
| Cam roller contact | the task's gap and penetration tolerances | [cam.py](../src/articraft/sdk/cam.py) | Contact is the function of a cam; a gap means the follower is not driven |
| Part overlap | 5 mm depth / 5e-7 m³ volume at each checked pose | [testing.py](../src/articraft/sdk/testing.py) (`DEFAULT_OVERLAP_*`) | Ignores mesh-tessellation noise while catching parts that pass through each other |
| Compile time | 900 s | [settings.py](../src/articraft/settings.py) | Bounds a stuck geometry operation |

**What happens with a wrong result:**
- **A wrong path** means a part that does not do its job.
- **A missed collision** means a part that jams or breaks on first use.
- **An open loop** means a mechanism that cannot be assembled.

That is why each of these blocks a PASS, or marks it for review.

## Accept, review, or reject

Every run ends with one of three verdicts, shown in the CLI, the GUI and `record.json`:

| Verdict | Meaning | What the user does |
|---|---|---|
| **PASS** | The verifier passed and found nothing for a person to check | Accept the file |
| **PASS – needs review** | It passed, but `review_reasons` lists something a person must look at | Open the viewer, check each reason, then accept or reject |
| **FAIL** | No verified artifact (verifier failure, repair cap, cost cap, or turn limit) | Read the error; rephrase or retry |

A pass **needs review** when any of these hold ([compiler/worker.py](../src/articraft/compiler/worker.py) `review_reasons`):

1. The verifier recorded an overlap or joint-separation diagnostic.
2. The generated code declared `allow_overlap` or `allow_isolated_part`. The agent may declare these, but they are never trusted silently.
3. The articulation sweep was skipped and no solved motion was collision-checked.
4. The output is USDZ with no solver re-check and no Chrono solve, so the motion was checked only by independent joint sweeps.

**Tests:**
- `tests/test_agent_scenarios.py::test_allowed_overlap_marks_the_run_for_review`: generated code with `allow_overlap` gives `needs_review=true`.
- `tests/test_planar_synthesis.py::test_planar_tool_and_compiler_verify_saved_linkage[usdz-target]`: a clean planar four-bar gives `review_reasons == []`.
- `tests/test_agent_scenarios.py::test_record_persists_duration_rounds_and_the_usdz_review_reason`: a plain USDZ box is flagged by rule 4.
