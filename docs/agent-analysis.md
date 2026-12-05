# MechForge Agent Analysis

**EECE 503P/798S · Agentic Systems · Fall 2026**  
Course project technical report · 5 December 2026

## Abstract

MechForge helps mechanism designers turn a motion specification into editable CAD and check the motion of the exported assembly. Its strongest demonstrated advantage is the ability to export **mechanically coupled assemblies that reproduce the requested motion from a stored input drive**. Native replay of the paired coupled-mechanism exports yielded a mean maximum position error of **0.842 mm**, or **0.0661%** of target travel. Articraft produced accurate directly commanded previews and tracked both scored robot-arm tasks more closely. These outcomes measure export completion, programmed trajectory accuracy, and motion produced by the exported mechanism's own constraints.

The evidence includes paired evaluations, a historical same-agent ablation, a versioned failure investigation, and an offline replay of the exported geared carriage. The [measurement ledger](agent-analysis-evidence/measurements.json) supplies the scenario-level evidence behind the percentages.

## 1. User workflow and acceptance

The intended user is a mechanism designer or engineering student who must deliver an editable assembly that meets a motion specification. For a geared transfer carriage, this means sizing the transmission and guide, authoring geometry, creating the shaft and sliding joints, prescribing the input motion, and checking the carriage advance, dwell, and return. Failure late in that sequence can force a change to link lengths, mate placement, or part geometry and a repeat of the motion checks. A plausible rest pose gives the user little information about a jam, open loop, or missed stroke during motion.

In the documented transfer-carriage case, MechForge assembled a compound gear-and-rack layout, stored an input drive, compiled the CAD, and returned an FCStd. Reopening the delivered export with the SDK reproduced a **0.753982 m** carriage advance and the requested return. In another documented workflow, a four-bar generation needed feedback for both a Python test error and interference at a joint. It reached a passing compile after setting the pin-to-hole clearance to **0.1 mm**. These records locate the rework in the prototype workflow. Estimating manual design time or the prevalence of these problems in industry would require additional user evidence.

A usable result has a current export, the right actuation, and measured motion within the specification. The user can apply the following acceptance rules.

| Decision | Evidence required |
| --- | --- |
| **Accept for kinematic use** | The final export matches the compiled workspace, the requested drive reproduces the full sampled motion, target errors are within the task's tolerance, and no blocking check remains. |
| **Review** | A diagnostic or an authored allowance needs engineering judgment, the physical reference point is ambiguous, or the report only demonstrates motion under directly prescribed output commands when passive motion is required. |
| **Reject or revise** | The export is missing or stale, the assembly cannot complete its required movement, a blocking overlap occurs, or a specified limit is exceeded. |

Use the explicit task tolerance first. The SDK defaults provide a fallback for guiding generation. The planar workflow uses **1 mm** position and **0.05 rad** yaw defaults, and the serial workflow defaults to **3% of the target bounding-box diagonal** for position. These compiler settings and benchmark normalization serve different purposes. The benchmark normalizes a measured maximum error by the prescribed path length. For the archived four-bar and CAM acceptance cases, the thresholds fixed in the prompts were **51.8° ± 2°** rocker swing and **12.0 ± 0.5 mm** lift. Their measured values, **51.76°** and **11.96 mm**, satisfy those thresholds. The frozen slider-crank case called for **50 ± 1 mm** stroke and clearance along the full cycle. A real collision prevented acceptance even when the synthesis geometry was viable. [SDK motion specification](../src/articraft/sdk/docs/common/43_planar_synthesis.md) · [Historical acceptance measurements](agent-analysis-evidence/measurements.json)

## 2. Agentic design and system boundary

The agent interprets the requested function, selects a topology and construction strategy, decides which synthesis tool or SDK operation to use, and decides which repair to attempt after feedback. A fixed rule set can solve a known linkage or evaluate a given geometry. It has less leverage when the prompt leaves the architecture, reference frame, joints, and trade-offs open. The pick-and-place prompt illustrates this freedom. The baseline chose a Cartesian gantry with a rotary wrist. MechForge chose a different four-joint topology. Both respected the permitted design choices and could be scored on the same physical task.

```mermaid
flowchart LR
    U["User prompt and motion specification"] --> A["Agent chooses design and repair actions"]
    A --> W["Editable CAD workspace"]
    A --> S["Numerical synthesis and stored drives"]
    W --> C["Compiler and rebuilt-assembly checks"]
    S --> C
    C -->|Structured feedback| A
    C --> R["Run record, artifact and motion evidence"]
    R --> H["User inspects, accepts or requests revision"]
```

The numerical tools solve trajectory, linkage, CAM, or transmission constraints. The compiler checks the rebuilt assembly and returns structured findings. The human specifies the task and provider, starts generation, inspects the evidence, and chooses whether to use or revise the result. Revisions create a new run linked to the source. This division lets the model explore repairs while the acceptance decision remains grounded in explicit checks and human judgment.

Two simpler alternatives were evaluated. The Articraft baseline generated CAD directly under the same comparison prompts. A historical same-agent ablation disabled synthesis tools, cycle collision checks, the review verdict, and the repair cap. Both variants were then checked with a common offline verifier. The full configuration achieved **66.7% verified acceptance**, compared with **0% verified acceptance and 100% review** for the ablated configuration. These results apply to the combined feature set. A separate smoke trace shows the direct effect of a single design choice. Increasing a pin's diameter to eliminate its clearance introduced interference, and the agent repaired it by restoring running clearance. [Architecture](agent.md) · [Historical evaluation](https://github.com/Suhaib-AbuRaidah/Agentic_Systems_Project/blob/b7da16a2876d6ec81ca77dab0c23dd09590ce44d/docs/RESULTS.md) · [Smoke trace](https://github.com/Suhaib-AbuRaidah/Agentic_Systems_Project/blob/b7da16a2876d6ec81ca77dab0c23dd09590ce44d/docs/traces/SMOKE_RUN.md)

## 3. Baselines, provenance, and test design

The primary baseline was a clean checkout of upstream Articraft at `f3853d3`. The paired comparison used the same text specification within each pair, GPT-6 Luna at medium reasoning effort, a 100-turn limit, and the same externally metered **$0.30 allowance per attempt**. Both agents exported USDZ on the robotic cases. On the coupled cases, the production export paths were MechForge FCStd and upstream USDZ. This measures the capability delivered by each system, including its format and tooling. The historical same-agent result addresses a related question under the common verifier and its own **$1.50** cap. It is a separate experiment.

Prompts cover serial robots, gears, racks, CAMs, and combined transmissions. The historical tasks were frozen before execution. The extended follow-up deliberately used shorter travel and simpler follower layouts, so difficulty and generation snapshot vary across the programme. The original six-axis pick-and-place attempt was interrupted, and the scored pick-and-place experiment used the revised four-joint brief. The inspection-arm development run reused the saved baseline while the modified implementation changed. Treat the results as scenario-level comparisons, with the strongest protection against tuning in the frozen historical experiment. The ledger records the scope of each percentage and every unavailable outcome.

The independent scorer defines the functional feature in the exported geometry, aligns both outcomes to **201 matching motion parameters**, and measures maximum position error and, where applicable, orientation or unwrapped output-angle error. Errors are expressed in physical units. Normalized position error divides maximum error by the target path length. Each scenario contributes one maximum to a mean. Partial replay or missing exports retain their status and available evidence without receiving a full-path measurement. A stationary export can have full parameter-grid coverage under the substitution rule. That coverage describes the grid, and the absence of native motion remains a separate finding.

Three evidence levels answer different questions.

| Evidence | Question answered |
| --- | --- |
| Native FCStd drive with passive constraints | Does the exported mechanism generate the required output from its prescribed input? |
| Stationary USDZ substitution | How far does the delivered rest pose fall from the requested trajectory when the comparison has no executable input-only playback? |
| Authored direct preview, scored separately | How closely does the exported geometry track when its author supplies joint commands for the input and output? |

## 4. Task completion and verified motion

### Mechanically coupled assemblies

Across the coupled scenarios with a final export from both systems, MechForge completed the sampled motion through the exported constraints in **100%** of its paired cases. The baseline in that cohort was scored at its stationary exported pose for the artifact-first comparison. Re-scoring the baseline with its own direct joint commands shows accurate geometric tracking under those commands.

| Mean of scenario maximums | MechForge native replay | Articraft stationary export | Articraft direct preview |
| --- | ---: | ---: | ---: |
| Position error | **0.842 mm** | 681.451 mm | Approximately 0 mm |
| Normalized position error | **0.0661%** | 48.7937% | Approximately 0% |
| Output shaft angle error, where specified | **0.0917°** | 195.0000° | 0.0000° |

The geared transfer carriage is the clearest demonstration. The reopened FCStd retains a **−0.5** gear ratio and a **−0.12 m/rad** rack relation. Driving only the input produced **753.982 mm** of travel and a **−360°** output swing. Maximum errors were **0.652 mm** and **0.311°** on the benchmark grid. The paired Articraft preview reached the programmed trajectory to numerical precision under explicit output commands. The [portable replayer](agent-analysis-evidence/replay.py) reproduces the native result and independently recomputes the two baseline scores from the paired export and saved preview samples.

The rack-driven inspection shuttle produced the largest MechForge positional deviation in this cohort, **3.648 mm**. The native export had 21 fixed input waypoints. Reconstructing the target with linear interpolation between those waypoints reproduced the measured motion to within `6.5e-12 m`, and the interpolation itself accounts for the peak deviation. The coupling solved correctly within numerical precision in the recorded data. Waypoint density determined the accuracy of the delivered motion law in that case.

### Robot-arm trajectories

| Scenario | MechForge max position and orientation errors | Articraft max position and orientation errors |
| --- | ---: | ---: |
| Four-joint pick-and-place | 6.279 mm and 1.741° | Approximately 0 mm and 0° |
| Cylindrical inspection | 7.001 mm and 0.267° | 6.502 mm and 0.123° |

Articraft tracked both scored robot-arm tasks more closely. Its executable Cartesian solution exploited the allowed choice of topology in the pick-and-place case. The inspection-arm comparison also illustrates why the evaluator measures the actual working feature. MechForge's error was **1.643 mm** at the authored tool origin and **7.001 mm** at the optical window. The ledger uses the window on both arms.

### Completion and uncertainty

Among scenarios with recorded outcomes for both agents, the selected MechForge outcomes included a final export in **80%** of cases and Articraft in **100%**. This calculation includes the completed inspection retry for MechForge. The coupled CAM lifting and sample-lifter scenarios account for the failed MechForge outcomes in that comparison. Prompt-only tasks, one-sided outcomes, and an unfinished case with a passing intermediate compile are visible in the ledger. They contribute to coverage accounting without entering paired accuracy means.

Removing each coupled scenario in turn moved the MechForge mean maximum position error between **0.280 and 1.010 mm**. The shuttle accounts for much of this sensitivity. This is a descriptive check of dependence on case selection. The benchmark uses one model setting, evolving project snapshots, and selected prompts. The results establish reproducible behavior for these artifacts, with general success rates still unmeasured.

## 5. Tools, state, interface, and human control

| Component | Contract and failure behavior |
| --- | --- |
| **CLI, desktop and API** | Route the prompt, provider settings, optional reference image, and output format into one run. The desktop shows status, cost, and compiler feedback, opens the artifact viewer, and starts revisions from a selected source run. |
| **Run workspace and tools** | File APIs resolve paths within the allowed scope, and SDK documents have a read-only path. The scoped tool context owns shell sessions, workspace digests, and current compile state. |
| **Synthesis and compile workers** | Accept a motion task and assembly inputs, return a saved solution or named diagnostics, and check the rebuilt geometry and joints. File and task checksums protect the relationship between a solution and the workspace being compiled. |
| **Run history and playback** | Save the trace, record, numbered artifacts, and functional trajectory. Success requires a fresh compile and a current artifact. The viewer reads version-matched motion. The showcase places selected final exports in a common scene and replays their saved motion. |

Run state is local to the workspace and record. Context compaction manages model conversation state. Revision copies the source workspace and relevant synthesis inputs into a new run, then requires a new compile for the resulting geometry. A failed compile can retain an intermediate artifact for inspection. The final record must identify a publishable current result. In the present compiler, authored blocking tests and registered motion verification determine acceptance. Some automatic USDZ diagnostics are advisory. FCStd motion validation treats unallowed overlap as blocking.

The offline regression checks exercised a malformed tool response, an altered synthesis input that made a previous result stale, missing results, and a valid revision. They verified that malformed input is logged, stale results are rejected, and a valid repair or revision can still finish through the normal API. The interface exposes the outcome through status, compiler cards, **Run history**, and the result viewer. [Desktop workflow](desktop.md) · [Compile worker](../src/articraft/compiler/worker.py) · [Agent loop](../src/articraft/agent/harness.py)

![Annotated MechForge desktop showing the compiler feedback, artifact viewer, and revision controls](../assets/desktop/review-and-revise.png)

### Security and authority

The protected assets are account credentials, user files outside the workspace, and the integrity of the published result. Scoped file tools reject an external resolved path and writes through the SDK documentation link. Child processes are started without environment variables ending in `_API_KEY`. Artifact selection checks the recorded path, and normal completion requires a current compile. The user initiates generation and revisions and makes the acceptance decision from the evidence.

The offline check used temporary fixtures and dummy credentials. A file read outside the scoped workspace and a write through the SDK documentation link were rejected. A legitimate SDK-document read remained available, and the subprocess checks confirmed that the dummy environment credential was absent. The threat model still includes files accessible to the OS account. The compile and shell workers execute model-authored code with that account's permissions. Path rules and environment filtering are limited controls. The historical threat assessment documents the residual risk to a credential file when generated code runs without an OS sandbox. [Path checks](../src/articraft/agent/tools/_paths.py) · [Child environment](../src/articraft/agent/_child_process.py) · [Threat assessment](https://github.com/Suhaib-AbuRaidah/Agentic_Systems_Project/blob/b7da16a2876d6ec81ca77dab0c23dd09590ce44d/docs/THREAT_MODEL.md)

## 6. Operating constraints, cost, and latency

The direct comparison used a **$0.30 metered allowance**, medium reasoning, and a **100-turn** limit per attempt. The metering wrapper reserved worst-case cost before sending a request, reconciled provider usage, and stopped a request when the remaining balance could no longer fund it. MechForge's current default compile timeout is **900 seconds**. The research allowance was enforced by the comparison harness and should be distinguished from the normal application's turn and timeout settings.

| Selected completed coupled pairs | MechForge | Articraft |
| --- | ---: | ---: |
| Mean generation wall time | 496.24 s | 665.67 s |
| Mean API cost | $0.05495 | $0.07027 |

In this cohort MechForge used **25.45% less wall time** and **21.81% less API spend** on average. Removing a scenario at a time gave savings ranges of **9.07–34.73%** for time and **12.96–27.48%** for cost. The figures cover completed coupled pairs and measure observed generation time and provider charges.

Failed attempts matter to the decision. The modified inspection arm cost **$0.163** for the final successful generation and **$0.816** when its recorded unsuccessful development attempts are charged to that delivered task. The measured configurations varied both the trajectory search and how the turn budget was communicated. With the budget reminder rewriting the prompt prefix, the attempt recorded **zero cached input tokens** and stopped at **$0.297** under its allowance. The stable-prefix revision completed at **$0.163**, with about **98.2%** of reported input tokens cached. The revision appended the changing reminder to the conversation so the prefix remained reusable. These logged outcomes support the cache explanation and show why per-attempt cost alone can hide the practical cost of obtaining one useful result. They are development runs with different search histories.

The older same-agent experiment provides a complementary trade-off. FULL cost **$0.217 per verified pass**, including the failure in the numerator, and its median generation time was **722 s**. The ablated mode had a **392 s** median and its outputs went to review, so a cost per verified pass was undefined. For an urgent preliminary shape, the lighter pipeline can end sooner. For a mechanism going into further design work, the recorded cost of verification and repairs belongs in the delivery estimate. [Cost and attempt ledger](agent-analysis-evidence/measurements.json)

## 7. Traces, failure matrix, and regression evidence

### Success trace

The geared carriage prompt specified gear tooth counts, a transfer stroke, and a single permitted input. The agent generated the compound train, attached the carriage through the rack relation, and stored the independent shaft drive in the CAD. The published export reopened with the two transmission relations intact. The offline audit verified a full sampled cycle and matching output motion. [Original prompt](agent-analysis-evidence/geared-carriage-prompt.md) · [Fixture and measured score](agent-analysis-evidence/measurements.json)

The four-bar smoke trace shows a repair within a successful run. An incorrect SDK attribute in the agent-authored test initially prevented geometry checks. The compiler localized the error and a one-line repair allowed the next compile. A later clearance edit introduced interference over the sampled cycle. The agent restored running clearance. The final workspace passed the planar re-check over **361 rebuilt states** and the verifier's **23-state collision check**. A remaining pin-clearance diagnostic was visible to the user. [Compile-by-compile trace](https://github.com/Suhaib-AbuRaidah/Agentic_Systems_Project/blob/b7da16a2876d6ec81ca77dab0c23dd09590ce44d/docs/traces/SMOKE_RUN.md)

### Failure matrix

| Failure scenario | Expected behavior | Recorded result, recovery, and final state |
| --- | --- | --- |
| Stale trajectory task or shifted tool point | Refuse validation against stale targets or the wrong physical feature | The current trajectory regression rejects the stale task and incorrect rebuilt tip. It verifies the valid matching fixture before injecting those changes. |
| Malformed tool argument or active worker timeout | Report a recoverable error or terminate the worker, with no late result publication | The logging fixture records the malformed response and continues. The solver timeout and cancellation fixtures check cleanup. A harder fixture writes a candidate before the worker exits and verifies that the timeout invalidates that candidate. |
| Unauthorized file scope or inherited credential | Protect the scoped file action and strip the credential from the model-authored child environment | The safe fixtures block the outside read, SDK-document write, and outside shell working directory. Legitimate SDK documentation access works. A separate child-process check observes that the dummy credential is absent. |
| CAM profile or contact failure | Surface the numerical or geometric failure and withhold a verified final mechanism | The lifting-platform attempt hit the turn limit after the CAM roller offset could not be represented within **0.05 mm**. The sample lifter stopped at the turn limit with failed FCStd kinematic validation. Intermediate geometric files can exist in the trace. The outcome ledger marks these attempts as failed. |
| Coupled CAM transfer with geometry interference | Preserve the diagnosis and stop within the allowance | The transfer-arm attempt retained evidence of both a CAM orientation miss and CAD overlap, then stopped when the metered allowance could not fund the next request. It had no verified final export. |

### Root cause and regression

In the historical slider-crank failure, the compiler repeated the same collision for every visited pose. Recorded feedback totaled **866 KB**, and two context compactions occurred during repair. Offline re-rendering reproduced the original signal stream and showed that grouping by failing part pair reduced a **450,091-byte** compile message to **3,136 bytes**. A paid rerun with grouped feedback produced **6.8 KB** across all compiles and zero compactions, but it still failed on contact in the repaired design. That distinguishes a feedback fault from the geometric condition and the agent's own API mistakes.

A subsequent joint-contact rule admitted contact up to **1 µm average overlap thickness** between directly joined parts. The verifier kept the earlier real penetrations blocked. The rerun with the rule passed at **50.00 mm** stroke. An offline check with the earlier verifier would reject that same design on the documented contact checks. A fresh **60 ± 1 mm** variant still failed after repeated mistakes reading the solver result and a real **9 mm** guide penetration. It also exposed check names that placed the pose index in the middle of the name. Offline re-rendering of that trace after the grouping repair reduced **94,861 bytes to 4,394 bytes**. [Historical error investigation](https://github.com/Suhaib-AbuRaidah/Agentic_Systems_Project/blob/b7da16a2876d6ec81ca77dab0c23dd09590ce44d/docs/ERROR_ANALYSIS.md) · [Current compiler feedback tests](../tests/test_compiler_feedback.py)

## 8. Engineering quality and reproducibility

The project isolates model adapters, the generation loop, workspace ownership, synthesis workers, and the compiler. The transmission regression introduces inconsistency between sampled waypoints and checks that the verifier catches it. The saved-motion regression retains a valid moving example and checks that a changed task is rejected. A separate native CAM proof of concept verified the solver and CAD interchange over **721 poses** across a full turn. The saved CAD profile and simulated follower agreed within **3.05 × 10⁻⁸ mm** on that engineered fixture. This is a subsystem result. The end-to-end CAM cases above additionally depend on the agent's synthesis and geometry choices. [Native validation data](../Project_extra_tools/freecad_chrono/artifacts/bspline/validation.json)

The standard project install includes the desktop app. Use `uv run mechforge --gui` to generate a mechanism, inspect compiler feedback, and replay the saved result. The separate showcase illustrates the playback of selected final exports at fixed frame times. [Desktop instructions](desktop.md) · [Motion showcase](../README.md)

The code and regression checks in this report were reviewed at `937012c938e2ed269874fdfeac2c124b1f0ccbf9`, which is included in the submitted main history. The ledger records the individual generation snapshots and prompt hashes. The bundled carriage artifacts are original exports verified by SHA-256. The companion files include the prompt, scored preview samples, measurement values, and scenario outcomes. [MechForge course repository](https://github.com/Suhaib-AbuRaidah/Agentic_Systems_Project) · [Measurement ledger](agent-analysis-evidence/measurements.json)

From the repository root, install the project and the [FreeCAD and PyChrono runtimes](../Project_extra_tools/freecad_chrono/README.md#run) for FCStd replay. Use the course project's Python 3.12 environment on Linux for the native check.

```sh
uv sync --python 3.12 --group dev
bash Project_extra_tools/freecad_chrono/install_native.sh
uv run --no-sync python docs/agent-analysis-evidence/replay.py
```

The offline replay reopens the final FCStd in Chrono, uses only the drive recorded in the export, measures body transforms over the same grid, checks its agreement with the archived score, and also checks the paired USDZ and saved preview. The expected native maximums are **0.652102 mm** and **0.311356°**, with a reproducibility tolerance of **0.005 mm** and **0.002°** for comparison against the archived measurements. The baseline stationary calculation yields **753.982237 mm** and **360.000000°**. The saved direct-preview samples yield effectively zero error. This offline step recalculates the direct-preview score from saved samples.

Reproduce a failure and its valid control without model credentials.

```sh
uv run python -m pytest -q \
  tests/test_trajectory_synthesis.py::test_optimized_feedback_requires_matching_rebuilt_tip_and_detects_stale_target \
  tests/test_trajectory_synthesis.py::test_timeout_invalidates_a_result_written_before_worker_exit \
  tests/test_agent_tools.py::test_read_rejects_path_escape \
  tests/test_agent_tools.py::test_read_can_open_symlinked_sdk_docs
```

The project team reproduced the listed measurements and passed **20 focused offline regression checks** covering the tool, solver, publication, security, and desktop contracts. The commands above give an independent reviewer a numerical check and a reproducible failure case. Live generation can produce a different design under the same prompt and settings.

## Conclusion

MechForge's clearest contribution is the delivery of editable CAD that carries an executable mechanical constraint chain from an independent input to a measured output. The strongest paired cases demonstrate that ability across gear and rack mechanisms, and the historical verifier distinguishes deliverable motion from a plausible reference pose. The baseline remains competitive for directly commanded trajectories and final-export reliability. CAM authoring, precise functional frame selection, and repair-loop reliability remain the clearest improvement areas.

## Appendix. Rubric evidence and comparison sets

| Criterion | Evidence in this report |
| --- | --- |
| 1. User and workflow | Section 1 traces prototype design, rebuild, interference diagnosis, and handoff through documented engineering cases. |
| 2. Success and user value | Section 1 gives acceptance, review, and revision conditions and applies frozen motion thresholds. |
| 3. Agentic design | Section 2 compares agent choices with deterministic checks and the same-agent ablation. Section 7 traces a repair that changed the result. |
| 4. Baseline and test design | Section 3 documents shared inputs, frozen versus development cases, selection, unequal capabilities, and three playback protocols. |
| 5. Task completion | Section 4 separates finalized exports, verified motion, missing outcomes, and sensitivity to case selection. |
| 6. Tools, state, and interface | Section 5 identifies contracts, GUI behavior, run state, and stale or malformed input checks. |
| 7. Traces and diagnosis | Section 7 connects successful and failed repairs to compiler findings, offline re-rendering, and a rerun. |
| 8. Operating constraint and cost | Section 6 compares matched cost and latency and charges failed attempts in the inspection case. |
| 9. Failure handling | Section 7 records expected and observed behavior, retries, candidate invalidation, and terminal states. |
| 10. Security and human control | Section 5 links threat boundaries to safe denial and allow-path tests and identifies the remaining OS-level exposure. |
| 11. Error analysis and regression | Section 7 follows repeated feedback, contact policy, a fresh variant, and the corrective regression. |
| 12. Engineering quality | Sections 5 and 8 identify interfaces, dependencies, version, and valid and broken contract checks. |
| 13. Reproducibility and report | Section 8 and the bundle provide pinned inputs, commands, checksum-verified artifacts, and a numerical comparison tolerance. |

The primary export-completion percentage uses the ledger rows where both systems recorded terminal outcomes. The mechanically coupled paired mean uses the rows with measured native motion and a scored baseline export. Direct-preview scores reuse those same baseline CAD exports. Robotic runs use physical tool references and corresponding trajectory samples. Prompt-only and unfinished rows remain available for coverage accounting. The historical ablation uses its own frozen set and verifier. [Complete evidence ledger](agent-analysis-evidence/measurements.json)
