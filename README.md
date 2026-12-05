# ![MechForge](assets/readme/mechforge-wordmark.svg)

MechForge is a course project that turns a text description or reference image into
a 3D mechanism with moving parts. The agent writes editable Python CAD code, uses
compiler feedback to refine the model, and saves both the source and the exported
assembly so you can inspect how the result was built.

![Five MechForge mechanisms operating together in the 3D showcase](assets/readme/mechforge-showcase.gif)

*All five mechanisms in this showcase were generated with MechForge.*

## <img src="assets/readme/section-mark.svg" alt="">What MechForge can build

- **Articulated objects** with rigid bodies, joints, and motion limits.
- **Mechanisms with target motion**, including robot arms that follow a path and
  closed-loop linkages that meet point, pose, or joint-motion targets.
- **Mechanisms with coupled parts**, including cams and followers, spur gears,
  and rack-and-pinion drives.

## <img src="assets/readme/section-mark.svg" alt="">Quickstart

You need Python 3.11 or newer, uv, and an API key for your model provider.
These steps use OpenAI, the default provider.

1. Install the project from the repository root.

   ```sh
   uv sync --group dev
   ```

2. Create a `.env` file and set `OPENAI_API_KEY`. See the
   [example configuration](.env.example) and the [provider guide](docs/providers.md).

3. Generate a slider-crank with a 40 mm stroke and playback of one full revolution.

   ```sh
   uv run mechforge "Build a slider-crank with a 20 mm crank radius, an 80 mm connecting rod, and an inline slider. Use planar synthesis for one full crank revolution and save playback showing the 40 mm slider stroke."
   ```

4. Open the result. Replace `YOUR_RUN_ID` with the ID printed by the generation command.

   ```sh
   uv run mechforge view runs/YOUR_RUN_ID
   ```

   The browser viewer opens USDZ and URDF exports. For FCStd, use FreeCAD or the optional
   [Chrono viewer](Project_extra_tools/freecad_chrono/README.md#watch-an-sdk-export-in-chrono).

> [!TIP]
> Select **Play trajectory** to watch the crank drive the slider through its stroke.

### Desktop app

```sh
uv run mechforge --gui
```

Generate a mechanism, inspect its motion, and revise it from **Run history**.
Follow the [desktop app tutorial](docs/desktop.md).

## <img src="assets/readme/section-mark.svg" alt="">How it works

1. The model writes build123d and SDK code in a local run workspace.
2. For motion tasks, it can call numerical synthesis tools to fit dimensions and joint
   motion to the requested targets.
3. The compiler builds the assembly in a separate Python process. It checks geometry
   and motion, runs tests written by the agent, and returns feedback for the next attempt.
4. MechForge saves run history under `runs/` by default. A successful run also records
   the path to the final export.

| Run file or directory | Contents |
| --- | --- |
| `workspace/main.py` | Editable Python source for the mechanism |
| `result/` | Exports and any saved motion data |
| `record.json` | Run status, compile attempts, and final artifact path |
| `conversation.jsonl` | Model messages and tool results |

## <img src="assets/readme/section-mark.svg" alt="">Guides

- [Usage](docs/usage.md) covers CLI options, reference images, revisions, export formats,
  synthesis workflows, and the Python API.
- [Simulation](docs/simulation.md) covers optional MuJoCo tests for USDZ results.
- [Agent design](docs/agent.md) explains the tool loop and compile contract.
- [SDK guide](docs/sdk.md) and [examples](examples/) show how to author mechanisms in Python.

## <img src="assets/readme/section-mark.svg" alt="">Development

```sh
uv run pytest -q -m 'not live and not volume'
uv run ruff check src/articraft tests
```

See the [test guide](tests/README.md) for the live and stress test commands.

## <img src="assets/readme/section-mark.svg" alt="">Credits and license

MechForge builds on the [Articraft project](https://github.com/mattzh72/articraft).
This repository is licensed under [Apache 2.0](LICENSE).
