# Using MechForge

Follow the [quickstart](../README.md#quickstart) to install the project and configure
a provider.

## Run from the command line

```sh
uv run mechforge --help
uv run mechforge generate --help
```

Pass the prompt directly or use the explicit `generate` subcommand. Add `--image`
with a local file to guide reconstruction.

```sh
uv run mechforge generate --image reference.png "Reconstruct this desk lamp with two adjustable hinges."
```

Reference images work with OpenAI, Anthropic, Gemini, and DeepSeek Flash.
Use `--provider` and `--model` to select an adapter and model, `--output-dir`
to change where runs are stored, or `--no-tui` for a plain-text run summary.
See [Model providers](providers.md) for keys and configuration.

Use a run ID or directory path to inspect a saved run. Replace `YOUR_RUN_ID`
with the actual ID.

```sh
uv run mechforge replay runs/YOUR_RUN_ID
uv run mechforge view runs/YOUR_RUN_ID
```

## Revise a saved design

In the desktop app, use **Edit object** to start a revision from a finished run.
From Python, pass the run directory as `source_run`. See the
[desktop revision walkthrough](desktop.md#inspect-and-revise-a-saved-run).

## Choose an export format

Pass `--artifact-format` on the CLI or `artifact_format` in the Python API.

| Format | When to use it |
| --- | --- |
| `auto` | The default. Selects USDZ for conventional assemblies and FCStd for advanced mates or mixed cam and transmission synthesis. |
| `usdz` | Inspect articulated models in the browser or run optional [MuJoCo simulations](simulation.md). |
| `urdf` | Export a fixed, revolute, or prismatic joint tree with OBJ meshes and available textures. Keep the bundle together when moving it. |
| `fcstd` | Export native FreeCAD geometry and use Chrono to validate motion, including advanced mates. |

For FCStd, set up the optional FreeCAD and PyChrono runtimes in a CPython 3.12 uv
environment with Conda on Linux x86-64. See the [native setup](../Project_extra_tools/freecad_chrono/README.md#run)
and the [FreeCAD export reference](../src/articraft/sdk/docs/common/51_freecad_export.md).

```sh
uv run mechforge generate --artifact-format fcstd "Build a crank-rocker four-bar linkage."
```

For USDZ, use `--textures` while generating or `uv run mechforge texture runs/YOUR_RUN_ID`
to apply texture maps requested in the saved model.

## Specify target motion

- **End-effector trajectory**. Give the path or equation, interval, coordinate
  frame, units, tolerance, and any orientation target.
  [Trajectory synthesis reference](../src/articraft/sdk/docs/common/42_trajectory_synthesis.md)
- **Planar linkage**. Specify the linkage topology if known and provide a point
  path, pose sequence, or prescribed joint motion.
  [Planar synthesis reference](../src/articraft/sdk/docs/common/43_planar_synthesis.md)
- **Cams, gears, and racks**. Describe the couplings and how the output should move
  as the input changes. The tools prepare constraints, share a planar solve, and
  finalize the data used to build each component.
  [Special mechanisms workflow](../src/articraft/sdk/docs/common/56_special_mechanisms.md)

For example, ask for a path in the robot arm's base frame.

```sh
uv run mechforge "Build an articulated arm whose tip follows x=0.3+0.1*cos(t), y=0.1*sin(t), z=0.2 metres in its base frame, for t from 0 to 2*pi, within 1 mm."
```

When a USDZ or URDF run has a saved trajectory, the browser viewer can play it.

```sh
uv run mechforge view runs/YOUR_RUN_ID --play-trajectory
```

## Use the Python API

Import `articraft` to call the same generation loop from a Python program.

```python
import articraft

result = articraft.generate("Build a desk lamp with two adjustable hinges.")
print(result.status, result.artifact)

if result.succeeded:
    revision = articraft.generate("Widen the lamp base.", source_run=result.run_dir)
    print(revision.artifact)
```

Use `await articraft.generate_async(...)` in an asyncio application.
Both functions support `image`, `provider`, `model`, `artifact_format`, and
`source_run`. See [the API implementation](../src/articraft/api.py) for all options.
