from math import pi, tau

from main import object_model
from articraft.sdk import ModelView, MotionStripView, render_view


def main() -> None:
    render_view(
        object_model,
        ModelView.top(width=900, height=650, show_joints=False, color_by="part"),
        "qa/previews/linkage_top.png",
    )
    render_view(
        object_model,
        ModelView.three_quarter(width=900, height=650, show_joints=False, color_by="part"),
        "qa/previews/linkage_3d.png",
    )
    render_view(
        object_model,
        MotionStripView(
            articulation="ground_crank",
            dof="rotZ",
            positions=(0.0, pi / 2, pi, 3 * pi / 2, tau),
            view=ModelView.top(width=380, height=280, show_joints=False),
        ),
        "qa/previews/linkage_cycle.png",
    )


if __name__ == "__main__":
    main()
