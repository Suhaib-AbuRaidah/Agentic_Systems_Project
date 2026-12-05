"""Preview and render MechForge mechanisms in a shared Three.js scene."""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO
from urllib.parse import unquote, urlsplit

from articraft.sdk.errors import SDKError

from .assets import prepare_run, read_json

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "output"


def positive(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return value


def scene_data(config: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    data = read_json(config)
    for name in ("width", "height", "fps", "sample_hz"):
        if type(data[name]) is not int or data[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if data["width"] % 2 or data["height"] % 2:
        raise ValueError("width and height must be even for H.264")
    duration = positive(data["duration"], "duration")
    frames = Fraction(str(duration)) * data["fps"]
    if frames.denominator != 1:
        raise ValueError("duration times fps must be a whole number of frames")
    data["frame_count"] = int(frames)
    if not data["mechanisms"]:
        raise ValueError("Choose at least one mechanism")

    cache = DEFAULT_OUTPUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    files = {}
    ids = {"all"}
    for index, mechanism in enumerate(data["mechanisms"]):
        name = mechanism["id"]
        if name in ids:
            raise ValueError(f"Duplicate or reserved mechanism ID: {name!r}")
        ids.add(name)
        positive(mechanism.get("speed", 1), f"{name} playback speed")
        sample_hz = mechanism.get("sample_hz", data["sample_hz"])
        if type(sample_hz) is not int or sample_hz < 1:
            raise ValueError(f"{name} sample_hz must be a positive integer")
        run = Path(mechanism["run"]).expanduser().resolve(strict=True)
        asset, paths = prepare_run(run, cache, sample_hz, textures=data.get("textures", True))
        prefix = f"/models/{index}/"
        for filename, path in paths.items():
            files[prefix + filename] = path
        mechanism.update(asset, asset_url=prefix)
        motion = asset["motion"]
        print(
            f"  {mechanism['label']} · {motion['seconds']:g}s · "
            f"{len(motion['frames'])} poses · {'loop' if motion['cyclic'] else 'forward/reverse'}",
            flush=True,
        )
        if missing := asset.get("missing_textures"):
            print(f"  Shapes use their saved colors for missing textures: {', '.join(missing)}")
    shots = data["camera"]["shots"]
    if len(shots) < 3 or any(shot["target"] not in ids for shot in shots):
        raise ValueError("Camera requires at least three shots with valid targets")
    return data, files


class FrameStream:
    def __init__(self, pipe: BinaryIO, pixels: int, frames: int):
        self.pipe = pipe
        self.frame_bytes = pixels * 4
        self.frames = frames
        self.count = 0
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.error = ""

    def write(self, index: int, size: int, source: BinaryIO) -> None:
        with self.lock:
            if self.done.is_set() or index != self.count or size != self.frame_bytes:
                raise ValueError(
                    f"Unexpected frame {index} ({size} bytes); wanted frame {self.count}"
                )
            remaining = size
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise OSError(f"Incomplete pixel data for frame {index}")
                self.pipe.write(block)
                remaining -= len(block)
            self.count += 1
            if self.count % 30 == 0 or self.count == self.frames:
                print(f"Encoded {self.count}/{self.frames} frames", flush=True)
            if self.count == self.frames:
                self.done.set()

    def fail(self, error: str) -> None:
        self.error = error
        self.done.set()


@contextmanager
def serve(
    data: dict[str, Any], files: dict[str, Path], stream: FrameStream | None = None
) -> Iterator[str]:
    three = HERE / "node_modules" / "three"
    if not (three / "build" / "three.module.js").is_file():
        raise ValueError("Install Three.js with npm ci --prefix Project_extra_tools/showcase")
    routes = {
        "/": HERE / "index.html",
        "/scene.js": HERE / "scene.js",
        **files,
    }
    bootstrap = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def start_response(self, mime: str, size: int) -> None:
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(size))
            self.end_headers()

        def do_GET(self) -> None:
            route = unquote(urlsplit(self.path).path)
            if route == "/scene.json":
                self.start_response("application/json", len(bootstrap))
                self.wfile.write(bootstrap)
                return
            path = routes.get(route)
            if path is None and route.startswith("/three/"):
                candidate = (three / route.removeprefix("/three/")).resolve()
                if candidate.is_relative_to(three):
                    path = candidate
            if path is None or not path.is_file():
                self.send_error(404)
                return
            mime = {
                ".js": "text/javascript",
                ".usdz": "model/vnd.usdz+zip",
            }.get(path.suffix, mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            with path.open("rb") as source:
                self.start_response(mime, path.stat().st_size)
                shutil.copyfileobj(source, self.wfile)

        def do_POST(self) -> None:
            if stream is None:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.path.startswith("/frame/"):
                    stream.write(int(self.path.removeprefix("/frame/")), size, self.rfile)
                elif self.path == "/error" and 0 < size <= 8192:
                    stream.fail(self.rfile.read(size).decode(errors="replace"))
                elif self.path == "/ready" and 0 < size <= 8192:
                    print(self.rfile.read(size).decode(errors="replace"), flush=True)
                else:
                    self.send_error(404)
                    return
                self.start_response("text/plain", 0)
            except (OSError, ValueError) as exc:
                stream.fail(str(exc))
                self.send_error(400)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            worker.join()


def browser_executable(override: str | None) -> str:
    browser = override or shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        raise ValueError("Install Chrome or Chromium, or specify --browser")
    return browser


def encode(
    data: dict[str, Any],
    files: dict[str, Path],
    output: Path,
    browser: str,
    *,
    timeout: float,
    software: bool,
    desktop_gl: bool,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg is required for MP4 encoding")
    width, height, fps = (data[key] for key in ("width", "height", "fps"))
    output = output.resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must have an .mp4 extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="showcase-", dir=output.parent) as temporary:
        folder = Path(temporary)
        encoded = folder / "video.mp4"
        encode_log = folder / "ffmpeg.txt"
        browser_log = folder / "browser.txt"
        ffmpeg_args = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-vf",
            "vflip",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(encoded),
        ]
        with (
            encode_log.open("wb") as encoder_errors,
            subprocess.Popen(ffmpeg_args, stdin=subprocess.PIPE, stderr=encoder_errors) as encoder,
        ):
            assert encoder.stdin is not None
            stream = FrameStream(encoder.stdin, width * height, data["frame_count"])
            try:
                with serve(data, files, stream) as url, browser_log.open("wb") as browser_errors:
                    args = [
                        browser,
                        "--headless=new",
                        "--no-first-run",
                        "--enable-unsafe-swiftshader",
                        "--disable-dev-shm-usage",
                        "--ignore-gpu-blocklist",
                        f"--user-data-dir={folder / 'chrome'}",
                    ]
                    if software:
                        args.extend(("--disable-gpu", "--use-angle=swiftshader"))
                    elif desktop_gl:
                        args.extend(("--ozone-platform=x11", "--use-gl=angle", "--use-angle=gl"))
                    with subprocess.Popen(
                        [*args, f"{url}?render=1"],
                        stdout=subprocess.DEVNULL,
                        stderr=browser_errors,
                    ) as chrome:
                        try:
                            deadline = time.monotonic() + timeout
                            while not stream.done.wait(0.25):
                                if chrome.poll() is not None:
                                    raise RuntimeError(
                                        browser_log.read_text(errors="replace")[-2500:]
                                    )
                                if time.monotonic() >= deadline:
                                    raise TimeoutError(
                                        f"Rendered {stream.count}/{stream.frames} frames"
                                    )
                            if stream.error:
                                raise RuntimeError(stream.error)
                        finally:
                            if chrome.poll() is None:
                                chrome.terminate()
                                try:
                                    chrome.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    chrome.kill()
                encoder.stdin.close()
                if encoder.wait(timeout=60):
                    raise RuntimeError(encode_log.read_text(errors="replace")[-2500:])
            except BaseException:
                encoder.kill()
                raise
        encoded.replace(output)
    print(f"Saved {output}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preview", "render"))
    parser.add_argument("--config", type=Path, default=HERE / "showcase.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "mechforge-showcase.mp4")
    parser.add_argument("--browser", help="Chrome or Chromium executable")
    graphics = parser.add_mutually_exclusive_group()
    graphics.add_argument(
        "--software", action="store_true", help="Use SwiftShader for headless WebGL"
    )
    graphics.add_argument(
        "--desktop-gl", action="store_true", help="Use OpenGL on a Linux X11 display"
    )
    parser.add_argument("--timeout", type=float, default=900, help="Render timeout in seconds")
    options = parser.parse_args()
    try:
        data, files = scene_data(options.config)
        if options.mode == "preview":
            with serve(data, files) as url:
                print(f"Preview at {url}", flush=True)
                threading.Event().wait()
        else:
            encode(
                data,
                files,
                options.output,
                browser_executable(options.browser),
                timeout=positive(options.timeout, "timeout"),
                software=options.software,
                desktop_gl=options.desktop_gl,
            )
    except KeyboardInterrupt:
        return 130
    except (OSError, SDKError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Showcase: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
