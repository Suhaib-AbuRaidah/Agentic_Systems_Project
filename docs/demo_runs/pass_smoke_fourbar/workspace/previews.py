import json
from pathlib import Path

from main import MECHANISM, object_model
from articraft.sdk import (
    LineOverlay,
    ModelView,
    MotionStripView,
    PointOverlay,
    render_view,
)


def main():
    points = MECHANISM["targets"][0]["positions"]
    z = 0.024
    path = tuple((p[0], p[1], z) for p in points)
    lines = tuple(LineOverlay(path[i], path[i + 1]) for i in range(len(path) - 1))
    marks = tuple(PointOverlay(path[i], label="trace") for i in (0, 18, 36, 54))
    render_view(
        object_model,
        ModelView.three_quarter(
            width=1000,
            height=760,
            show_joints=False,
            color_by="part",
            points=marks,
            lines=lines,
        ),
        "qa/previews/linkage_overall.png",
    )
    render_view(
        object_model,
        MotionStripView(
            articulation="ground_crank",
            dof="ground_crank.rotZ",
            positions=(0.0, 1.5707963268, 3.1415926536, 4.7123889804, 6.2831853072),
            view=ModelView.three_quarter(width=380, height=320, show_joints=False),
        ),
        "qa/previews/linkage_cycle.png",
    )


if __name__ == "__main__":
    main()
