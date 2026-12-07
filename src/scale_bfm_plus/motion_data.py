"""Open packed BONES Q1 references and export ScaleTrack motion libraries."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .q1_spec import Q1_VIRTUAL_BODY_NAMES


_SOURCE_FIELDS = {
    "root_pos_w": (3,),
    "root_quat_w": (4,),
    "root_lin_vel_w": (3,),
    "root_ang_vel_w": (3,),
    "joint_pos": (22,),
    "joint_vel": (22,),
}
_BODY_FIELDS = {
    "body_pos_w": 3,
    "body_quat_w": 4,
    "body_lin_vel_w": 3,
    "body_ang_vel_w": 3,
}


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _rotation_apply(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    uv = 2.0 * np.cross(quat[:, 1:], vector)
    return vector + quat[:, :1] * uv + np.cross(quat[:, 1:], uv)


def _rotation_compose(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_w, left_xyz = left[..., :1], left[..., 1:]
    right_w, right_xyz = right[..., :1], right[..., 1:]
    return np.concatenate(
        (
            left_w * right_w - (left_xyz * right_xyz).sum(-1, keepdims=True),
            left_w * right_xyz + right_w * left_xyz + np.cross(left_xyz, right_xyz),
        ),
        axis=-1,
    )


@dataclass(frozen=True)
class _Body:
    id: int
    parent: int
    pos: np.ndarray
    quat: np.ndarray | None
    inertial_pos: np.ndarray | None
    output: int | None
    joint_col: int | None
    joint_pos: np.ndarray | None
    joint_axis: np.ndarray | None
    joint_ref: float


class _Q1Kinematics:
    """Forward world link poses and velocities, with COM linear velocities for physical links."""

    def __init__(self, model: mujoco.MjModel, joint_names: list[str], body_names: tuple[str, ...]):
        roots = [body for body in range(1, model.nbody) if model.body_parentid[body] == 0]
        if len(roots) != 1:
            raise ValueError(f"Expected one Q1 root body, got {roots}")
        self.root = roots[0]
        root_joint = model.body_jntadr[self.root]
        if model.body_jntnum[self.root] != 1 or model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected a free joint at the Q1 root")
        self.track_ids = tuple(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in body_names)
        if len(set(self.track_ids)) != len(body_names) or min(self.track_ids) < 1 or self.track_ids[0] != self.root:
            raise ValueError(f"Expected unique MJCF tracking bodies, with the free root first: {body_names}")

        name_to_col = {name: col for col, name in enumerate(joint_names)}
        if len(name_to_col) != len(joint_names) or model.njnt != len(joint_names) + 1:
            raise ValueError("Packed Q1 joint names must match the model's unique named hinge joints")
        self.joint_ids = tuple(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names)
        if any(joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE for joint_id in self.joint_ids):
            raise ValueError("Packed Q1 joint names do not identify the model's hinge joints")

        # Only tracked links and their ancestors affect the output.
        needed = set(self.track_ids)
        for body in reversed(range(1, model.nbody)):
            if body in needed:
                needed.add(int(model.body_parentid[body]))
        output_columns = {body: col for col, body in enumerate(self.track_ids)}
        virtual_body_ids = {body for name, body in zip(body_names, self.track_ids) if name in Q1_VIRTUAL_BODY_NAMES}
        self.velocity_objects = tuple(
            mujoco.mjtObj.mjOBJ_XBODY if body in virtual_body_ids else mujoco.mjtObj.mjOBJ_BODY
            for body in self.track_ids
        )
        self.bodies = []
        for body in range(1, model.nbody):
            if body not in needed:
                continue
            joint_col = joint_pos = joint_axis = None
            joint_ref = 0.0
            if body != self.root and model.body_jntnum[body]:
                joint = model.body_jntadr[body]
                if model.body_jntnum[body] != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError(f"Unsupported joint at body {model.body(body).name}")
                joint_col = name_to_col[model.joint(joint).name]
                if np.any(model.jnt_pos[joint]):
                    joint_pos = model.jnt_pos[joint].astype(np.float32)
                joint_axis = model.jnt_axis[joint].astype(np.float32)
                joint_ref = float(model.qpos0[model.jnt_qposadr[joint]])
            local_quat = model.body_quat[body].astype(np.float32)
            inertial_pos = model.body_ipos[body].astype(np.float32)
            self.bodies.append(
                _Body(
                    id=body,
                    parent=int(model.body_parentid[body]),
                    pos=model.body_pos[body].astype(np.float32),
                    quat=local_quat if np.any(local_quat[1:]) else None,
                    inertial_pos=inertial_pos if body not in virtual_body_ids and np.any(inertial_pos) else None,
                    output=output_columns.get(body),
                    joint_col=joint_col,
                    joint_pos=joint_pos,
                    joint_axis=joint_axis,
                    joint_ref=joint_ref,
                )
            )

    def forward(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        length = len(inputs["root_pos_w"])
        outputs = {
            field: np.empty((length, len(self.track_ids), width), dtype=np.float32)
            for field, width in _BODY_FIELDS.items()
        }
        transforms = {}
        for body in self.bodies:
            if body.id == self.root:
                pos = inputs["root_pos_w"]
                quat = inputs["root_quat_w"]
                norm = np.linalg.norm(quat, axis=-1, keepdims=True)
                if np.any(np.abs(norm - 1.0) > 1e-3):
                    raise ValueError("Source has non-unit root quaternion")
                quat = quat / norm
                linear = inputs["root_lin_vel_w"]
                angular = inputs["root_ang_vel_w"]
            else:
                parent_pos, parent_quat, parent_linear, parent_angular = transforms[body.parent]
                pos = parent_pos + _rotation_apply(parent_quat, body.pos)
                quat = parent_quat if body.quat is None else _rotation_compose(parent_quat, body.quat)
                angular = parent_angular
                anchor = None
                if body.joint_col is not None:
                    half_angle = (inputs["joint_pos"][:, body.joint_col : body.joint_col + 1] - body.joint_ref) * 0.5
                    rotation = np.concatenate((np.cos(half_angle), np.sin(half_angle) * body.joint_axis), axis=-1)
                    axis_w = _rotation_apply(quat, body.joint_axis)
                    relative_angular = axis_w * inputs["joint_vel"][:, body.joint_col : body.joint_col + 1]
                    angular = parent_angular + relative_angular
                    if body.joint_pos is not None:
                        anchor = pos + _rotation_apply(quat, body.joint_pos)
                    quat = _rotation_compose(quat, rotation)
                    if anchor is not None:
                        pos = anchor - _rotation_apply(quat, body.joint_pos)
                linear = parent_linear + np.cross(parent_angular, pos - parent_pos)
                if anchor is not None:
                    linear += np.cross(relative_angular, pos - anchor)
            transforms[body.id] = pos, quat, linear, angular
            if body.output is not None:
                outputs["body_pos_w"][:, body.output] = pos
                outputs["body_quat_w"][:, body.output] = quat
                outputs["body_lin_vel_w"][:, body.output] = linear
                if body.inertial_pos is not None:
                    outputs["body_lin_vel_w"][:, body.output] += np.cross(
                        angular, _rotation_apply(quat, body.inertial_pos)
                    )
                outputs["body_ang_vel_w"][:, body.output] = angular
        return outputs

    def check_native(
        self, model: mujoco.MjModel, inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray]
    ) -> None:
        """Compare physical-link COM and virtual-link origin velocities against MuJoCo."""
        data = mujoco.MjData(model)
        pos_adr = model.jnt_qposadr[list(self.joint_ids)]
        vel_adr = model.jnt_dofadr[list(self.joint_ids)]
        velocity = np.zeros(6)
        native_quat = np.zeros(4)
        for frame in np.unique(np.linspace(0, len(inputs["root_pos_w"]) - 1, 4, dtype=int)):
            data.qpos[:3] = inputs["root_pos_w"][frame]
            quaternion = inputs["root_quat_w"][frame].astype(np.float64)
            mujoco.mju_normalize4(quaternion)
            data.qpos[3:7] = quaternion
            data.qpos[pos_adr] = inputs["joint_pos"][frame]
            data.qvel[:3] = inputs["root_lin_vel_w"][frame]
            root_inverse = quaternion.copy()
            root_inverse[1:] *= -1
            mujoco.mju_rotVecQuat(data.qvel[3:6], inputs["root_ang_vel_w"][frame].astype(np.float64), root_inverse)
            data.qvel[vel_adr] = inputs["joint_vel"][frame]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            for col, (body, obj_type) in enumerate(zip(self.track_ids, self.velocity_objects)):
                mujoco.mj_objectVelocity(model, data, obj_type, body, velocity, 0)
                native_quat[:] = data.xquat[body]
                quat = outputs["body_quat_w"][frame, col]
                if np.dot(native_quat, quat) < 0:
                    native_quat *= -1
                np.testing.assert_allclose(outputs["body_pos_w"][frame, col], data.xpos[body], atol=1e-5)
                np.testing.assert_allclose(quat, native_quat, atol=1e-5)
                np.testing.assert_allclose(outputs["body_ang_vel_w"][frame, col], velocity[:3], atol=5e-5)
                np.testing.assert_allclose(outputs["body_lin_vel_w"][frame, col], velocity[3:], atol=5e-5)


def _spans(ends: np.ndarray, selection: np.ndarray) -> list[tuple[int, int]]:
    result = []
    for clip in selection:
        start, end = int(ends[clip]), int(ends[clip + 1])
        if result and result[-1][1] == start:
            result[-1] = result[-1][0], end
        else:
            result.append((start, end))
    return result


def pack_q1_motions(
    source: Path,
    destination: Path,
    model_path: Path,
    body_names: tuple[str, ...],
    chunk_frames: int = 16384,
    max_motions: int | None = None,
    seed: int = 0,
    verify_source: bool = False,
) -> dict:
    """Convert a complete split or a deterministic clip subset without loading the split into RAM."""
    source, destination, model_path = source.resolve(), destination.resolve(), model_path.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if chunk_frames < 1 or (max_motions is not None and max_motions < 1):
        raise ValueError("Chunk size and clip limit must be positive")
    manifest = _read_json(source / "manifest.json")
    if manifest["status"] != "completed":
        raise ValueError(f"Incomplete input motion split at {source}")
    model_hash = _sha256(model_path)
    if manifest["model_sha256"] != model_hash:
        raise ValueError(f"Q1 MJCF checksum differs from input motion split at {source}")
    if verify_source:
        checksums = manifest["packed_file_sha256"]
        for name in (*_SOURCE_FIELDS, "motion_ends"):
            filename = f"{name}.npy"
            if _sha256(source / filename) != checksums.get(filename):
                raise ValueError(f"Packed source checksum mismatch for {source / filename}")
        print(f"Verified input NPY checksums in {source}", flush=True)
    joint_names = manifest["joint_names"]
    if len(joint_names) != _SOURCE_FIELDS["joint_pos"][0]:
        raise ValueError("The source motion split does not have 22 Q1 joint columns")
    fps = float(manifest["configuration"]["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid source FPS {fps}")
    names = _read_json(source / "motion_names.json")
    ends = np.load(source / "motion_ends.npy", allow_pickle=False)
    if ends.dtype.kind not in "iu" or ends.shape != (len(names),) or len(set(names)) != len(names):
        raise ValueError("Invalid packed motion boundaries or duplicate clip names")
    ends = np.concatenate((np.zeros(1, dtype=np.int64), ends.astype(np.int64)))
    if np.any(np.diff(ends) <= 0) or ends[-1] != manifest["frames"] or len(names) != manifest["completed_clips"]:
        raise ValueError("Packed motion boundaries do not match the input manifest")
    arrays = {key: np.load(source / f"{key}.npy", mmap_mode="r", allow_pickle=False) for key in _SOURCE_FIELDS}
    for key, array in arrays.items():
        if array.dtype != np.float32 or array.shape != (ends[-1], *_SOURCE_FIELDS[key]):
            raise ValueError(f"Invalid packed source shape or dtype for {key}: {array.shape} {array.dtype}")

    selection = np.arange(len(names))
    if max_motions is not None and max_motions < len(selection):
        selection = np.sort(np.random.default_rng(seed).choice(selection, size=max_motions, replace=False))
    if not len(selection):
        raise ValueError("Empty input motion split")
    lengths = np.diff(ends)[selection]
    frame_count = int(lengths.sum())

    model = mujoco.MjModel.from_xml_path(str(model_path))
    kinematics = _Q1Kinematics(model, joint_names, body_names)
    index = {
        "fps": fps,
        "motion_names": [f"bones_seed/{names[i]}" for i in selection],
        "lengths": lengths.tolist(),
        "body_names": list(body_names),
        "joint_names": joint_names,
        "source_motion_file": str(source),
        "source_split": manifest["configuration"]["split"],
        "source_dataset_sha256": manifest.get("dataset_sha256"),
        "source_manifest_sha256": _sha256(source / "manifest.json"),
        "source_packed_file_checksums_verified": verify_source,
        "model_sha256": model_hash,
        "mujoco_version": mujoco.__version__,
        "body_linear_velocity_frame": "world_com",
        "body_link_origin_velocity_names": [name for name in body_names if name in Q1_VIRTUAL_BODY_NAMES],
        "frame_count": frame_count,
        "selection_seed": seed if len(selection) < len(names) else None,
    }
    shapes = {
        "joint_pos": (frame_count, len(joint_names)),
        "joint_vel": (frame_count, len(joint_names)),
        **{key: (frame_count, len(body_names), width) for key, width in _BODY_FIELDS.items()},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}_", dir=destination.parent))
    try:
        mapped = {
            key: np.lib.format.open_memmap(temp / f"{key}.npy", mode="w+", dtype=np.float32, shape=shape)
            for key, shape in shapes.items()
        }
        written = 0
        next_report = 1_000_000
        for span_start, span_end in _spans(ends, selection):
            for start in range(span_start, span_end, chunk_frames):
                stop = min(start + chunk_frames, span_end)
                inputs = {key: array[start:stop] for key, array in arrays.items()}
                if any(not np.isfinite(value).all() for value in inputs.values()):
                    raise ValueError(f"Nonfinite source value in frame range {start}:{stop} at {source}")
                outputs = kinematics.forward(inputs)
                if any(not np.isfinite(value).all() for value in outputs.values()):
                    raise ValueError(f"Nonfinite body state in frame range {start}:{stop} at {source}")
                if written == 0 or written + (stop - start) == frame_count:
                    kinematics.check_native(model, inputs, outputs)
                for key, value in (outputs | {key: inputs[key] for key in ("joint_pos", "joint_vel")}).items():
                    mapped[key][written : written + stop - start] = value
                written += stop - start
                if written >= next_report:
                    print(f"{destination.name} {written:,}/{frame_count:,} frames", flush=True)
                    next_report += 1_000_000
        if written != frame_count:
            raise RuntimeError(f"Motion frame export incomplete: {written}/{frame_count}")
        for array in mapped.values():
            array.flush()
        (temp / "index.json").write_text(json.dumps(index, ensure_ascii=False) + "\n")
        temp.rename(destination)
    except BaseException:
        shutil.rmtree(temp)
        raise
    return index
