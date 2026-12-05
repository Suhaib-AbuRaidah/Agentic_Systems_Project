from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest

from Project_extra_tools.showcase.__main__ import FrameStream
from Project_extra_tools.showcase.assets import pack_motion


def test_motion_loop_requires_matching_body_poses() -> None:
    rest = np.eye(4)
    moved = rest.copy()
    moved[0, 3] = 0.2

    closed = pack_motion(["slider"], [[rest], [moved], [rest]], 2)
    opened = pack_motion(["slider"], [[rest], [moved]], 2)

    assert closed["cyclic"]
    assert not opened["cyclic"]
    assert closed["frames"][1] == pytest.approx([0.2, 0, 0, 0, 0, 0, 1])
    with pytest.raises(ValueError, match="no moving bodies"):
        pack_motion(["slider"], [[rest], [rest]], 2)


def test_frame_stream_checks_sequence_and_writes_raw_pixels() -> None:
    pixels = BytesIO()
    stream = FrameStream(pixels, pixels=1, frames=2)

    with pytest.raises(ValueError, match="wanted frame 0"):
        stream.write(1, 4, BytesIO(b"rgba"))
    with pytest.raises(ValueError, match="wanted frame 0"):
        stream.write(0, 3, BytesIO(b"rgb"))

    stream.write(0, 4, BytesIO(b"rgba"))
    assert not stream.done.is_set()
    stream.write(1, 4, BytesIO(b"RGBA"))

    assert stream.done.is_set()
    assert pixels.getvalue() == b"rgbaRGBA"
