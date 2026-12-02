from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from build123d import Pos, Rot

from main import PLANAR_RESULT, object_model
from articraft.sdk import Material, ModelView, RigidBodyAssembly, WORLD, render_view

LAYERS = {"ground": 0.0, "crank": 0.008, "rod": 0.016, "slider": 0.024}
SHAPES = {
    "ground": (
        "base_plate", "crank_bearing_pedestal", "crank_thrust_flange", "crank_pivot_shaft",
        "left_rail_support_near", "left_rail_support_far", "left_linear_guide_rail",
        "right_rail_support_near", "right_rail_support_far", "right_linear_guide_rail",
    ),
    "crank": ("crank_plate", "crank_to_rod_pin", "crank_pin_thrust_cap"),
    "rod": ("connecting_rod_plate",),
    "slider": (
        "slider_carriage_top", "left_rail_shoe", "left_guide_hanger_front", "left_guide_hanger_rear",
        "right_rail_shoe", "right_guide_hanger_front", "right_guide_hanger_rear",
        "slider_rod_thrust_collar", "slider_to_rod_pin",
    ),
}


def snapshot(sample: dict, name: str) -> RigidBodyAssembly:
    static = RigidBodyAssembly(name)
    for part, shape_names in SHAPES.items():
        body = static.rigid_body(part)
        x, y, yaw = sample["bodies"][part]
        transform = Pos(x, y, LAYERS[part]) * Rot(Z=yaw * 180.0 / 3.141592653589793)
        source = object_model.get_rigid_body(part)
        for shape_name in shape_names:
            body.add(
                transform * source.shape(shape_name),
                name=shape_name,
                material=Material.STEEL,
            )
        static.joint(f"pose_lock_{part}", WORLD.at(), body.at())
    return static


def main() -> None:
    render_view(
        object_model,
        ModelView.three_quarter(show_joints=False, color_by="part", width=900, height=650),
        "qa/previews/slider_crank_overall.png",
    )
    render_view(
        object_model,
        ModelView.three_quarter(
            selected_parts=("crank", "rod"),
            show_joints=False,
            color_by="part",
            width=720,
            height=560,
        ),
        "qa/previews/slider_crank_joint_detail.png",
    )

    samples = PLANAR_RESULT["motion"]["body_poses"]
    indices = (0, 16, 32, 48, 64)
    tile_w, tile_h, label_h = 360, 300, 36
    strip = Image.new("RGB", (tile_w * len(indices), tile_h + label_h), (248, 249, 251))
    draw = ImageDraw.Draw(strip)
    for panel, index in enumerate(indices):
        path = f"qa/previews/.motion_pose_{panel}.png"
        render_view(
            snapshot(samples[index], f"slider_crank_pose_{panel}"),
            ModelView.three_quarter(show_joints=False, color_by="part", width=tile_w, height=tile_h),
            path,
        )
        with Image.open(path) as image:
            strip.paste(image.convert("RGB"), (panel * tile_w, label_h))
        angle = panel * 90
        draw.text((panel * tile_w + 12, 10), f"Crank {angle} deg", fill=(25, 35, 48))
        Path(path).unlink(missing_ok=True)
    strip.save("qa/previews/slider_crank_motion.png")


if __name__ == "__main__":
    main()
