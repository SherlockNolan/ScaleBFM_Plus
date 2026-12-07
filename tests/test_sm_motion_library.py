"""Motion fields behave identically across storage modes and simulator joint orders."""

import json

import numpy as np
import pytest
import torch

from sm_offline import load


@pytest.mark.parametrize("storage", ["gpu", "hybrid", "cpu_mmap"])
@pytest.mark.parametrize("world_size", [1, 2])
def test_motion_storage_order_and_indexing(tmp_path, storage, world_size):
    module = load("motion_lib")
    lengths = [3, 5, 7]
    motion_names = ["data/one", "data/two", "data/three"]
    body_names = ["root", "limb"]
    joint_names = ["first", "second"]
    index = {
        "body_names": body_names,
        "joint_names": joint_names,
        "lengths": lengths,
        "motion_names": motion_names,
    }
    (tmp_path / "index.json").write_text(json.dumps(index))
    shapes = {
        "joint_pos": (sum(lengths), 2),
        "joint_vel": (sum(lengths), 2),
        "body_pos_w": (sum(lengths), 2, 3),
        "body_quat_w": (sum(lengths), 2, 4),
        "body_lin_vel_w": (sum(lengths), 2, 3),
        "body_ang_vel_w": (sum(lengths), 2, 3),
    }
    data = {}
    for name, shape in shapes.items():
        data[name] = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        np.save(tmp_path / f"{name}.npy", data[name])
    library = module.MotionLibrary(
        str(tmp_path), body_names, joint_names[::-1], "cpu", storage=storage, world_size=world_size
    )
    expected_frames = []
    start = 0
    for name, length in zip(motion_names, lengths):
        if name in library.motion_names:
            expected_frames.extend(range(start, start + length))
        start += length
    frame_idx = torch.tensor([[0, 2], [1, 0]])
    flat = frame_idx.flatten()
    for name, original in data.items():
        expected = torch.from_numpy(original[expected_frames])
        if name.startswith("joint"):
            expected = expected.flip(-1)
        field = getattr(library, name)
        torch.testing.assert_close(field[frame_idx], expected[frame_idx])
        torch.testing.assert_close(field[1:4], expected[1:4])
        torch.testing.assert_close(field.index_select(0, flat), expected[flat])
        if name.startswith("body"):
            torch.testing.assert_close(field[frame_idx, 1], expected[frame_idx, 1])
    assert library.num_frames == len(expected_frames)
    torch.testing.assert_close(library.frame_last[library.starts], library.starts + library.lengths - 1)
