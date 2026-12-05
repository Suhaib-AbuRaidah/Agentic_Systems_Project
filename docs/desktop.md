# MechForge desktop app tutorial

Set up your provider key, then launch MechForge from the repository root.
[Quickstart](../README.md#quickstart)

```sh
uv run mechforge --gui
```

## Generate a slider-crank

![MechForge composer with numbered boxes around the options, prompt, and Generate button. The Reference image button is also outlined.](../assets/desktop/generate.png)

1. Choose a configured **Provider** and **Model**. Adjust **Effort** if available
   and leave **Artifact** on **Auto** for this example.
2. Enter the prompt below. Use **Reference image** to attach a local image if you have one.

   > Build a slider-crank with a 20 mm crank radius, an 80 mm connecting rod, and an inline slider. Use planar synthesis for one full crank revolution and save playback showing the 40 mm slider stroke.

3. Click **Generate**. The header tracks tokens, cost, and elapsed time.

## Inspect and revise a saved run

![MechForge showing a completed slider-crank run. Numbered boxes mark the history entry, Compiler card, run folder and viewer buttons, Edit object, and Generate revision.](../assets/desktop/review-and-revise.png)

1. Select a finished run in **Run history** to read its transcript.
2. Expand **Compiler** to see validation feedback and logs.
3. Click **Open USDZ viewer**, then select **Play trajectory** to watch the
   slider reciprocate as the crank rotates. Use **Run folder** to find the export
   and `workspace/main.py`. URDF runs also open in the browser. FCStd runs
   use the [optional Chrono viewer](../Project_extra_tools/freecad_chrono/README.md#watch-an-sdk-export-in-chrono).
4. Click **Edit object** and enter `Increase the crank radius to 25 mm and verify a 50 mm slider stroke.`
   You can also revise a failed run if it has a saved `workspace/main.py`.
5. Click **Generate revision**. MechForge copies the saved workspace and saves
   the revision as a separate run.
