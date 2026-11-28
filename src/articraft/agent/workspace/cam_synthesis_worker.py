"""Run disc-cam synthesis in the workspace's isolated solver process."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main(task: Path, output: Path) -> None:
    from articraft.sdk._cam_synthesis import synthesize_cam_mechanism

    raw = task.read_bytes()
    report = synthesize_cam_mechanism(json.loads(raw))
    if task.read_bytes() != raw:
        raise ValueError("Cam task changed during synthesis")
    report["task_digest"] = hashlib.sha256(raw).hexdigest()
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
