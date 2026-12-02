"""Run disc-cam synthesis in the workspace's isolated solver process."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main(task: Path, output: Path, planar_result: Path | None = None) -> None:
    raw = task.read_bytes()
    specification = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if planar_result is None:
        from articraft.sdk._cam_synthesis import synthesize_cam_mechanism

        report = synthesize_cam_mechanism(specification)
        report["task_digest"] = digest
    else:
        from articraft.sdk.special_mechanisms.cam import finalize_cam_mechanism

        report = finalize_cam_mechanism(specification, json.loads(planar_result.read_text()))
        report["cam_task_digest"] = digest
    if task.read_bytes() != raw:
        raise ValueError("Cam task changed during synthesis")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
