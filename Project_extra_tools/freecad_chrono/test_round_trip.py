from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest
from run import native_command, run


def test_solve_from_reopened_fcstd(tmp_path: Path) -> None:
    if not all(
        (Path(sys.prefix) / "opt" / f"articraft-{package}" / "conda-meta").is_dir()
        for package in ("freecad", "chrono")
    ):
        pytest.skip(
            "Install the optional FreeCAD and PyChrono libraries to test the CAD round trip"
        )

    authored = tmp_path / "authored"
    run(authored)
    document = authored / "bspline_cam.FCStd"
    report = json.loads((authored / "validation.json").read_text(encoding="utf-8"))
    assert report["passed"]
    for name, volume in {"Cam": 9062.620502838878, "Follower": 1500.0, "Ground": 14580.0}.items():
        assert report["input"]["bodies"][name]["cad_solid"]["volume_mm3"] == pytest.approx(volume)
    home_x = report["input"]["bodies"]["Follower"]["pose"]["position_mm"][0]
    assert report["input"]["point_on_curve"]["degree"] == 3
    assert report["solver"]["point_on_curve"] == "ChLinkLockPointSpline on a ChLineBSpline"

    edit = tmp_path / "edit_document.py"
    edit.write_text(
        """import sys
import FreeCAD as app

document = app.openDocument(sys.argv[1])
placement = document.Follower.Placement
placement.Base = placement.Base + app.Vector(1, 0, 0)
document.Follower.Placement = placement
document.Revolute.DriveDurationSeconds = 2.0
document.recompute()
document.saveAs(sys.argv[2])
app.closeDocument(document.Name)
""",
        encoding="utf-8",
    )
    edited = tmp_path / "edited.FCStd"
    native_command("freecad", edit, document, edited)
    result_dir = tmp_path / "solve_from_file"
    run(result_dir, edited)
    report = json.loads((result_dir / "validation.json").read_text(encoding="utf-8"))
    with (result_dir / "trajectory.csv").open(encoding="utf-8", newline="") as stream:
        trajectory = list(csv.DictReader(stream))

    assert report["passed"]
    assert report["input"]["document_sha256"] == hashlib.sha256(edited.read_bytes()).hexdigest()
    assert report["input"]["bodies"]["Follower"]["pose"]["position_mm"][0] == pytest.approx(
        home_x + 1
    )
    assert len(trajectory) == report["cad_profile"]["samples"] == 721
    assert float(trajectory[0]["follower_position_mm"]) == pytest.approx(home_x, abs=1e-6)
    assert report["trajectory"]["follower_stroke_mm"] > 5
    assert float(trajectory[-1]["time_s"]) == pytest.approx(2)
    assert float(trajectory[-1]["solved_cam_deg"]) == pytest.approx(360)
    assert max(float(row["cad_profile_residual_mm"]) for row in trajectory) < 1e-5
    assert report["redundancy"]["maximum_redundant_rows"] == 0
    assert report["redundancy"]["restoring_guide_plane_redundant_rows"] == 1
