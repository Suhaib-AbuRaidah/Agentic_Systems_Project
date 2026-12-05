# MechForge mechanism showcase

Preview and render five MechForge runs in one Three.js scene. The default
scene produces a 15-second H.264 MP4 at 1920 x 1080 and 30 FPS.

## Setup

From the repository root, synchronize the Python project and install the
pinned Three.js package.

```sh
uv sync
npm ci --prefix Project_extra_tools/showcase
```

The preview runs in a WebGL browser. Rendering requires Chrome or Chromium
and FFmpeg with libx264. FCStd inputs use the same FreeCAD and PyChrono
runtimes as the existing kinematics tools. [Native runtime setup](../freecad_chrono/README.md#run)

## Preview and render

```sh
uv run python -m Project_extra_tools.showcase preview
uv run python -m Project_extra_tools.showcase render
```

Open the localhost URL printed by the preview command. Scrub the timeline
or turn off **Camera path** to orbit the mechanisms. Both modes use the
same scene and playback functions.

The default video is written to `output/mechforge-showcase.mp4` inside this
directory. Use `--output` to choose another MP4 path. Use `--browser` to
select a Chrome or Chromium executable and `--software` to force software
WebGL when hardware rendering is unavailable. On a Linux X11 display,
`--desktop-gl` selects the desktop OpenGL driver.

## Configure the scene

Pass `--config path/to/scene.json` to use a copy of
[showcase.json](showcase.json). Run paths are relative to the working directory.

- `duration`, `width`, `height`, and `fps` set the movie parameters. The
  duration multiplied by the frame rate must yield a whole frame count.
- Each mechanism has a run, display label, `position` in metres, and
  `heading` in degrees around the vertical Z axis. Position is the XY centre
  and Z elevation of the swept model bounds. Geometry stays at its original
  physical scale.
- Each mechanism can set a playback `speed` multiplier and a `phase` offset
  in source seconds. `sample_hz` sets the Chrono sampling rate and has a
  per-mechanism override.
- Each camera shot targets a mechanism ID or `all`. Set its azimuth,
  elevation, and distance multiplier. An optional XYZ `offset` moves
  its aim in metres. The camera travels a closed spline and holds the
  opening view for `wide_hold` seconds at either end.
- Set `labels` to false to hide floor labels. Set `textures` to false to
  display FCStd shapes with their saved colours.

## Motion and frame timing

The tool finds the final artifact in each run's `record.json`. For FCStd,
it extracts the original meshes and appearance using the FreeCAD viewer
tools and solves the stored independent drives with Chrono. The feed and
clamp run uses its verified 20 Hz Chrono schedule. For USDZ, the showcase
replays saved body frames or reconstructs world poses from the saved
functional joint path using the SDK kinematics. Joint-path timing follows
the existing USDZ viewer's eight-second playback convention.

Closed motion repeats. Open motion plays forward and back through the
same poses. The default speeds make each model complete a whole number
of cycles in the clip. Prepared geometry and poses are cached in
`output/cache/` and the original run files are opened read-only.

The renderer evaluates scene time as frame index divided by FPS. It
streams raw WebGL pixels directly to FFmpeg. Browser or encoder delays
affect how long rendering takes, while the video keeps its fixed frame count
and motion timing.
