#!/usr/bin/env python3
"""Generate gesture1 (stop) upper-body CSV in G1 joint space.

Output format: 14 columns, no header — left arm 7 + right arm 7 (radians).
Compatible with ArmMotionPlayer extract mode ``cols == arm_dof`` (14).

Does not modify deploy / training code.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np

# Allow running as `python scripts/traffic_gesture/create_gesture1.py`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from trajectory import (  # noqa: E402
    CONTROL_FREQUENCY,
    DT,
    MAX_JOINT_ACC,
    MAX_JOINT_VEL,
    build_default_key_default,
    validate_discrete_vel_acc,
)

# ---------------------------------------------------------------------------
# G1-29 loco defaults (deploy.yaml default_joint_pos / HOME_KEYFRAME_LOCO)
# Left arm indices in 29DoF: 15..21; right: 22..28
# ---------------------------------------------------------------------------

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

ARM_JOINT_NAMES: tuple[str, ...] = LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES

# Motor / policy indices in G1-29 ordering
LEFT_ARM_INDICES: tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_INDICES: tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)

# Loco default arm poses (rad)
Q_LEFT_DEFAULT = np.array([0.0, 0.18, 0.0, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
Q_RIGHT_DEFAULT = np.array([0.0, -0.18, 0.0, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)

# Gesture1 stop key pose (left arm only; manually tuned in Robot Viewer)
Q_LEFT_KEY = np.array(
    [
        -2.05,  # left_shoulder_pitch
        0.49,  # left_shoulder_roll
        0.00,  # left_shoulder_yaw
        1.52,  # left_elbow
        1.30,  # left_wrist_roll
        -0.14,  # left_wrist_pitch
        0.93,  # left_wrist_yaw
    ],
    dtype=np.float64,
)

# Hard joint limits from g1.xml (left arm)
LEFT_ARM_LIMITS: dict[str, tuple[float, float]] = {
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.97222, 1.97222),
    "left_wrist_pitch_joint": (-1.61443, 1.61443),
    "left_wrist_yaw_joint": (-1.61443, 1.61443),
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "outputs"


def check_limits(q_left: np.ndarray, label: str) -> list[str]:
    """Return list of limit-violation messages (empty if OK). Does not clamp."""
    msgs: list[str] = []
    for name, val in zip(LEFT_ARM_JOINT_NAMES, q_left, strict=True):
        lo, hi = LEFT_ARM_LIMITS[name]
        if val < lo or val > hi:
            msgs.append(f"{label}: {name}={val} outside [{lo}, {hi}]")
    return msgs


def validate_trajectory(
    traj_14: np.ndarray,
    q_left_default: np.ndarray,
    q_left_key: np.ndarray,
    q_right_default: np.ndarray,
) -> None:
    """Raise AssertionError / ValueError if trajectory fails checks."""
    if traj_14.ndim != 2 or traj_14.shape[1] != 14:
        raise ValueError(f"expected (T, 14), got {traj_14.shape}")
    if not np.isfinite(traj_14).all():
        bad = np.argwhere(~np.isfinite(traj_14))
        raise ValueError(f"NaN/Inf at rows/cols {bad[:10].tolist()} ...")

    left = traj_14[:, :7]
    right = traj_14[:, 7:]

    if not np.allclose(left[0], q_left_default, atol=1e-9):
        raise AssertionError(f"first frame left != q_default: {left[0]} vs {q_left_default}")
    if not np.allclose(left[-1], q_left_default, atol=1e-9):
        raise AssertionError(f"last frame left != q_default: {left[-1]} vs {q_left_default}")
    if not np.allclose(right, q_right_default[None, :], atol=1e-9):
        raise AssertionError("right arm must stay at loco default for all frames")

    # Key pose must appear (hold / arrival)
    dists = np.linalg.norm(left - q_left_key[None, :], axis=1)
    if dists.min() > 1e-9:
        raise AssertionError(f"q_key never reached; min distance={dists.min()}")
    key_idx = int(np.argmin(dists))
    if not np.allclose(left[key_idx], q_left_key, atol=1e-9):
        raise AssertionError("key frame not exactly q_key")

    # Joint limits on entire trajectory (left arm)
    for t in range(left.shape[0]):
        msgs = check_limits(left[t], f"frame {t}")
        if msgs:
            raise AssertionError("; ".join(msgs))

    # Max adjacent delta
    dq = np.abs(np.diff(traj_14, axis=0))
    if dq.size == 0:
        print("max |Δq|: n/a (single frame)")
        return
    flat = np.unravel_index(int(np.argmax(dq)), dq.shape)
    frame_i, joint_i = int(flat[0]), int(flat[1])
    print(
        f"max |Δq| per step = {dq[frame_i, joint_i]:.6f} rad "
        f"at frame {frame_i}->{frame_i + 1}, joint={ARM_JOINT_NAMES[joint_i]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate gesture1 stop CSV (14-col arms).")
    parser.add_argument(
        "--control-frequency",
        type=float,
        default=CONTROL_FREQUENCY,
        help="CSV sample rate in Hz (default: 50). Preview at 50 Hz before changing deploy motion_dt.",
    )
    parser.add_argument(
        "--move-to-key-duration",
        type=float,
        default=None,
        help="Override default→key duration (s). Default: auto from vel/acc limits.",
    )
    parser.add_argument("--hold-duration", type=float, default=0.5)
    parser.add_argument(
        "--move-to-default-duration",
        type=float,
        default=None,
        help="Override key→default duration (s). Default: auto from vel/acc limits.",
    )
    parser.add_argument(
        "--fixed-duration",
        action="store_true",
        help="Use classic fixed 0.8s moves instead of auto duration "
        "(unless explicit --move-*-duration is set).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory (default: <repo>/outputs)",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Optional filename; default gesture1_stop_YYYYMMDD.csv",
    )
    args = parser.parse_args()

    freq = float(args.control_frequency)
    limit_msgs = check_limits(Q_LEFT_KEY, "q_key")
    if limit_msgs:
        print("ERROR: q_key exceeds joint limits (not clamped):")
        for m in limit_msgs:
            print(" ", m)
        sys.exit(1)

    q_arm_default = np.concatenate([Q_LEFT_DEFAULT, Q_RIGHT_DEFAULT])
    q_arm_key = np.concatenate([Q_LEFT_KEY, Q_RIGHT_DEFAULT])

    move_to_key = args.move_to_key_duration
    move_to_default = args.move_to_default_duration
    if args.fixed_duration:
        if move_to_key is None:
            move_to_key = 0.8
        if move_to_default is None:
            move_to_default = 0.8

    auto = move_to_key is None or move_to_default is None
    print(
        f"duration mode: {'auto vel/acc (None overrides)' if auto else 'explicit/fixed'}  "
        f"(MAX_JOINT_VEL={MAX_JOINT_VEL}, MAX_JOINT_ACC={MAX_JOINT_ACC})"
    )
    traj_14, counts = build_default_key_default(
        q_arm_default,
        q_arm_key,
        move_to_key_duration=move_to_key,
        hold_duration=args.hold_duration,
        move_to_default_duration=move_to_default,
        control_frequency=freq,
        joint_names=ARM_JOINT_NAMES,
        verbose=True,
    )

    validate_trajectory(traj_14, Q_LEFT_DEFAULT, Q_LEFT_KEY, Q_RIGHT_DEFAULT)
    vel_stats = validate_discrete_vel_acc(
        traj_14,
        dt=1.0 / freq if freq > 0 else DT,
        max_joint_vel=MAX_JOINT_VEL,
        max_joint_acc=MAX_JOINT_ACC,
        joint_names=ARM_JOINT_NAMES,
        segment_ranges=counts.get("segment_ranges"),
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"gesture1_stop_{date.today().strftime('%Y%m%d')}.csv"
    out_path = out_dir / out_name

    np.savetxt(out_path, traj_14, delimiter=",", fmt="%.8f")

    total_duration = (traj_14.shape[0] - 1) / freq if traj_14.shape[0] > 1 else 0.0

    print("=== gesture1 CSV generated ===")
    print(f"out_path:              {out_path}")
    print(f"control_frequency:     {freq} Hz")
    print(f"move_to_key duration:  {counts['move_to_key_duration']:.6f} s")
    print(f"move_to_key samples:   {counts['move_to_key_samples']} "
          f"(intervals={counts['move_to_key_intervals']})")
    print(f"hold samples appended: {counts['hold_samples_appended']} "
          f"(intervals={counts['hold_intervals']})")
    print(f"move_to_default duration: {counts['move_to_default_duration']:.6f} s")
    print(f"move_to_default samples: {counts['move_to_default_samples']} "
          f"(intervals={counts['move_to_default_intervals']})")
    print(f"CSV total rows:        {counts['total_rows']}")
    print(f"CSV total duration:    {total_duration:.4f} s  "
          f"(=(rows-1)/freq)")
    print(
        f"CSV global max |v|/|a|: "
        f"{vel_stats['global_max_velocity']:.6f} rad/s / "
        f"{vel_stats['global_max_acceleration']:.6f} rad/s^2  "
        f"ok={vel_stats['ok']}"
    )
    print("left arm joints / indices:")
    for name, idx in zip(LEFT_ARM_JOINT_NAMES, LEFT_ARM_INDICES, strict=True):
        print(f"  [{idx:2d}] {name}")
    print(f"q_default (left): {Q_LEFT_DEFAULT.tolist()}")
    print(f"q_key    (left): {Q_LEFT_KEY.tolist()}")
    print(f"q_default (right, held): {Q_RIGHT_DEFAULT.tolist()}")
    print("CSV columns: 14 = left_arm(7) + right_arm(7), no waist, no header")


if __name__ == "__main__":
    main()
