#!/usr/bin/env python3
"""Generate gesture5 upper-body CSV in G1 joint space.

Mirror of gesture3 (L↔R): left arm holds forward pose; right arm waves.

Output: 14 columns, no header — left arm 7 + right arm 7 (radians).
Same interpolation / CSV / 50 Hz convention as create_gesture1/2/3.

Keyframe sequence (all visited):
  P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7(=P0)

Motion:
  - P1: right stays at P0; left moves to gesture pose
  - P2..P6: left stays; right alternates P2 ↔ P0
  - P7: both arms return to P0
  - Hold 0.02 s after every keyframe (full pose freeze)
  - Move segments: rest-to-rest quintic + auto-duration

G1 L↔R mirror (from gesture2 convention):
  pitch / elbow / wrist_pitch keep sign;
  roll / yaw / wrist_roll / wrist_yaw negate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from trajectory import (  # noqa: E402
    CONTROL_FREQUENCY,
    DT,
    MAX_JOINT_ACC,
    MAX_JOINT_VEL,
    compute_segment_duration,
    hold_pose,
    interpolate_quintic,
    num_intervals,
    validate_discrete_vel_acc,
)

# ---------------------------------------------------------------------------
# Joint names / indices (G1-29 loco order)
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

LEFT_ARM_INDICES: tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_INDICES: tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)

ARM_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.97222, 1.97222),
    "left_wrist_pitch_joint": (-1.61443, 1.61443),
    "left_wrist_yaw_joint": (-1.61443, 1.61443),
    "right_shoulder_pitch_joint": (-3.0892, 2.6704),
    "right_shoulder_roll_joint": (-2.2515, 1.5882),
    "right_shoulder_yaw_joint": (-2.618, 2.618),
    "right_elbow_joint": (-1.0472, 2.0944),
    "right_wrist_roll_joint": (-1.97222, 1.97222),
    "right_wrist_pitch_joint": (-1.61443, 1.61443),
    "right_wrist_yaw_joint": (-1.61443, 1.61443),
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "traffic_gesture_auto"

# Same P0 as gesture1 / gesture2 / gesture3
Q_LEFT_P0 = np.array([0.0, 0.18, 0.0, 1.40, 0.0, 0.0, 0.0], dtype=np.float64)
Q_RIGHT_P0 = np.array([0.0, -0.18, 0.0, 1.40, 0.0, 0.0, 0.0], dtype=np.float64)

# P1 left = L↔R mirror of gesture3 Q_RIGHT_P1
Q_LEFT_P1 = np.array([-2.10, 0.50, -1.30, 1.50, 0.0, 0.0, 1.30], dtype=np.float64)

# P2 / P4 / P6 right = L↔R mirror of gesture3 Q_LEFT_WAVE
Q_RIGHT_WAVE = np.array([-1.0, 0.15, 0.0, 1.40, 0.0, 0.0, 0.0], dtype=np.float64)

LEGACY_REST_DURATIONS = {
    "P0→P1": 0.8,
    "P1→P2": 0.5,
    "P2→P3": 0.5,
    "P3→P4": 0.5,
    "P4→P5": 0.5,
    "P5→P6": 0.5,
    "P6→P7": 0.8,
}

# Hold after P0..P7 (s). Same as gesture3: 0.02 s at every keyframe.
DEFAULT_HOLD_DURATIONS = (0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02)

KEYFRAME_NAMES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")
SEGMENT_NAMES = (
    "P0→P1",
    "P1→P2",
    "P2→P3",
    "P3→P4",
    "P4→P5",
    "P5→P6",
    "P6→P7",
)


def build_keyframes() -> list[np.ndarray]:
    """构造 gesture5 的 8 个关键帧姿态 P0..P7。

    功能:
      - P0: 双臂 loco 默认姿（与 gesture1/2/3 相同）
      - P1: 右臂不动(=P0 右)；左臂到 Q_LEFT_P1
      - P2: 左臂不动(=P1 左)；右臂到 Q_RIGHT_WAVE
      - P3: 左臂不动；右臂回 P0
      - P4: 左臂不动；右臂同 P2
      - P5: 左臂不动；右臂同 P0
      - P6: 左臂不动；右臂同 P2
      - P7: 双臂回 P0

    输入:
      无（使用模块级常量 Q_LEFT_P0 / Q_RIGHT_P0 / Q_LEFT_P1 / Q_RIGHT_WAVE）

    输出:
      list[np.ndarray]: 长度 8，每个元素 shape=(14,)，dtype=float64
        布局: [left_arm(7), right_arm(7)]，单位 rad
    """
    p0 = np.concatenate([Q_LEFT_P0.copy(), Q_RIGHT_P0.copy()])

    p1 = p0.copy()
    p1[0:7] = Q_LEFT_P1.copy()

    p2 = p1.copy()
    p2[7:14] = Q_RIGHT_WAVE.copy()

    p3 = p1.copy()  # right back to P0; left stays P1
    p3[7:14] = Q_RIGHT_P0.copy()

    p4 = p2.copy()  # right wave again; left stays
    p5 = p3.copy()  # right P0
    p6 = p2.copy()  # right wave
    p7 = p0.copy()  # both to P0

    return [p0, p1, p2, p3, p4, p5, p6, p7]


def check_pose_limits(q14: np.ndarray, label: str) -> list[str]:
    """检查 14 维手臂姿态是否超出关节限位（不 clamp，只报告）。

    功能:
      对照 ARM_JOINT_LIMITS，逐关节判断是否越界。

    输入:
      q14:   np.ndarray, shape=(14,) 或可广播到 14
             左臂 7 + 右臂 7，单位 rad
      label: str，错误信息前缀（如 "P1" / "frame 12"）

    输出:
      list[str]: 越界说明列表；空列表表示全部在限位内
    """
    msgs: list[str] = []
    for name, val in zip(ARM_JOINT_NAMES, q14, strict=True):
        lo, hi = ARM_JOINT_LIMITS[name]
        if val < lo or val > hi:
            msgs.append(f"{label}: {name}={val} outside [{lo}, {hi}]")
    return msgs


def validate_trajectory(
    traj: np.ndarray,
    keyframes: list[np.ndarray],
) -> None:
    """校验整条轨迹是否满足 gesture5 几何与限位约束。

    功能:
      - 检查 traj 形状 / 有限值
      - 检查关键帧左右臂定义是否正确（P1 右=P0 右、P2..P6 左固定等）
      - 检查首尾帧分别为 P0 / P7
      - 检查每个关键帧至少出现一次
      - 检查全轨迹关节限位
      - 打印相邻帧最大 |Δq|

    输入:
      traj:      np.ndarray, shape=(T, 14)，完整手臂轨迹
      keyframes: list[np.ndarray]，长度 8，每个 shape=(14,)

    输出:
      None
      失败时 raise ValueError / AssertionError；成功时可能 print 统计信息
    """
    if traj.ndim != 2 or traj.shape[1] != 14:
        raise ValueError(f"expected (T, 14), got {traj.shape}")
    if not np.isfinite(traj).all():
        bad = np.argwhere(~np.isfinite(traj))
        raise ValueError(f"NaN/Inf at {bad[:10].tolist()}")

    p0, p1, p2, p3, p4, p5, p6, p7 = keyframes

    if not np.array_equal(p7, p0):
        raise AssertionError("P7 must equal P0")
    if not np.allclose(p1[7:14], p0[7:14], atol=1e-12):
        raise AssertionError("P1 right must equal P0 right")
    if not np.allclose(p1[0:7], Q_LEFT_P1, atol=1e-12):
        raise AssertionError("P1 left mismatch")
    if not np.allclose(p2[7:14], Q_RIGHT_WAVE, atol=1e-12):
        raise AssertionError("P2 right mismatch")
    if not np.allclose(p2[0:7], Q_LEFT_P1, atol=1e-12):
        raise AssertionError("P2 left must stay at P1 left")

    for name, pk in (("P3", p3), ("P5", p5)):
        if not np.allclose(pk[7:14], Q_RIGHT_P0, atol=1e-12):
            raise AssertionError(f"{name} right must equal P0 right")
        if not np.allclose(pk[0:7], Q_LEFT_P1, atol=1e-12):
            raise AssertionError(f"{name} left must stay at P1 left")

    for name, pk in (("P4", p4), ("P6", p6)):
        if not np.allclose(pk[7:14], Q_RIGHT_WAVE, atol=1e-12):
            raise AssertionError(f"{name} right must equal P2 right")
        if not np.allclose(pk[0:7], Q_LEFT_P1, atol=1e-12):
            raise AssertionError(f"{name} left must stay at P1 left")

    if not np.allclose(traj[0], p0, atol=1e-9):
        raise AssertionError(f"first frame != P0: {traj[0]}")
    if not np.allclose(traj[-1], p7, atol=1e-9):
        raise AssertionError(f"last frame != P7(=P0): {traj[-1]}")

    for name, pk in zip(KEYFRAME_NAMES, keyframes, strict=True):
        dists = np.linalg.norm(traj - pk[None, :], axis=1)
        if dists.min() > 1e-9:
            raise AssertionError(f"{name} never reached; min dist={dists.min()}")

    for t in range(traj.shape[0]):
        msgs = check_pose_limits(traj[t], f"frame {t}")
        if msgs:
            raise AssertionError("; ".join(msgs))

    dq = np.abs(np.diff(traj, axis=0))
    if dq.size == 0:
        print("max |Δq|: n/a")
        return
    flat = np.unravel_index(int(np.argmax(dq)), dq.shape)
    fi, ji = int(flat[0]), int(flat[1])
    print(
        f"max |Δq| per step = {dq[fi, ji]:.6f} rad "
        f"at frame {fi}->{fi + 1}, joint={ARM_JOINT_NAMES[ji]}"
    )


def _append_move(
    pieces: list[np.ndarray],
    ranges: list[tuple[str, int, int]],
    seg: np.ndarray,
    label: str,
) -> None:
    """把一段轨迹拼进 pieces，并去掉与上一段重复的端点。

    功能:
      - 若 seg 为空则跳过
      - 若与 pieces 末帧姿态相同，丢弃 seg 首帧再拼接（避免重复采样点）
      - 记录该段在最终轨迹中的 [start, end) 行号范围

    输入:
      pieces: list[np.ndarray]，已有轨迹片段（会被原地修改）
      ranges: list[tuple[str, int, int]]，段标签与行范围（会被原地追加）
      seg:    np.ndarray, shape=(N, 14) 或 (14,)；要追加的一段
      label:  str，段名（如 "P1→P2" / "hold@P3"）

    输出:
      None（副作用：更新 pieces、ranges）
    """
    seg = np.asarray(seg, dtype=np.float64)
    if seg.ndim == 1:
        seg = seg[None, :]
    if seg.size == 0:
        return
    if not pieces:
        start = 0
        pieces.append(seg)
        end = int(seg.shape[0])
    else:
        start = int(sum(p.shape[0] for p in pieces))
        if np.allclose(pieces[-1][-1], seg[0], rtol=0.0, atol=1e-12):
            if seg.shape[0] == 1:
                return
            start = start - 1
            pieces.append(seg[1:])
            end = int(sum(p.shape[0] for p in pieces))
        else:
            pieces.append(seg)
            end = int(sum(p.shape[0] for p in pieces))
    ranges.append((label, start, end))


def _rest_move(
    q0: np.ndarray,
    q1: np.ndarray,
    *,
    label: str,
    control_frequency: float,
    duration: float | None,
    auto: bool,
    verbose: bool,
) -> tuple[np.ndarray, float]:
    """生成 rest-to-rest 五次多项式插值段（端点速度/加速度为 0）。

    功能:
      - q0≈q1 时跳过，返回空轨迹
      - auto=True 或 duration=None：按速度/加速度上限自动算时长
      - 否则用显式 duration
      - 调用 interpolate_quintic 生成采样点

    输入:
      q0:                np.ndarray, shape=(14,)，起点姿态
      q1:                np.ndarray, shape=(14,)，终点姿态
      label:             str，段名（用于日志）
      control_frequency: float，采样频率 Hz（通常 50）
      duration:          float | None，显式时长(s)；auto 时忽略
      auto:              bool，是否自动算时长
      verbose:           bool，是否打印时长计算过程

    输出:
      (seg, duration)
        seg:      np.ndarray, shape=(N, 14)；N=0 表示跳过
        duration: float，实际使用的时长(s)；跳过时为 0.0
    """
    if np.allclose(q0, q1, rtol=0.0, atol=1e-12):
        if verbose:
            print(f"{label}: identical poses → skip move (0 frames added)")
        return np.zeros((0, q0.size), dtype=np.float64), 0.0

    if duration is None or auto:
        duration = compute_segment_duration(
            q0,
            q1,
            control_frequency=control_frequency,
            joint_names=ARM_JOINT_NAMES,
            label=label,
            verbose=verbose,
        )
    else:
        duration = float(duration)
        if verbose:
            print(f"{label}: using explicit/fixed duration={duration:.6f}s")
    seg = interpolate_quintic(q0, q1, duration, control_frequency)
    return seg, float(duration)


def build_gesture5_trajectory(
    keyframes: list[np.ndarray],
    *,
    control_frequency: float,
    hold_durations: list[float],
    auto: bool,
    rest_durations: dict[str, float] | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """组装完整 gesture5 轨迹：依次经过 P0..P7，每个关键帧后 hold。

    功能:
      - 从 P0 开始（可选 hold@P0）
      - 依次 rest-to-rest 插值: P0→P1→…→P7
      - 每段结束后按 hold_durations[i] 冻结姿态
      - 拼接去重端点，返回整条轨迹与统计信息

    输入:
      keyframes:         list[np.ndarray]，长度 8，每个 shape=(14,)
      control_frequency: float，采样频率 Hz
      hold_durations:    list[float]，长度 8，P0..P7 后停顿时长(s)
      auto:              bool，True=按 vel/acc 自动时长；False=用 rest_durations
      rest_durations:    dict[str, float] | None，固定时长表（仅 auto=False）
                         key 如 "P0→P1"
      verbose:           bool，是否打印每段时长计算

    输出:
      (traj, counts)
        traj:   np.ndarray, shape=(T, 14)，完整轨迹
        counts: dict，统计信息，主要字段:
          - segment_durations: dict[str, float]  各移动段时长
          - move_samples:      dict[str, int]    各移动段采样点数
          - move_intervals:    dict[str, int]    各移动段间隔数
          - hold_durations:    list[float]       各关键帧 hold
          - hold_samples_appended: list[int]     各 hold 追加帧数
          - hold_intervals:    list[int]
          - segment_ranges:    list[(label, start, end)]
          - total_rows:        int               CSV 总行数
    """
    if len(keyframes) != 8:
        raise ValueError(f"expected 8 keyframes, got {len(keyframes)}")
    if len(hold_durations) != 8:
        raise ValueError(f"expected 8 hold durations, got {len(hold_durations)}")

    p0, p1, p2, p3, p4, p5, p6, p7 = keyframes
    holds = [float(h) for h in hold_durations]
    rest_durations = rest_durations or {}

    pieces: list[np.ndarray] = []
    move_ranges: list[tuple[str, int, int]] = []
    segment_durations: dict[str, float] = {}
    move_samples: dict[str, int] = {}
    hold_appended = [0] * 8

    # Start at P0 (+ optional hold@P0)
    if holds[0] > 0:
        h0 = hold_pose(p0, holds[0], control_frequency, include_start=True)
        pieces.append(h0)
        hold_appended[0] = int(h0.shape[0])
    else:
        pieces.append(p0[None, :])
        hold_appended[0] = 1

    segments = (
        ("P0→P1", p0, p1, 1),
        ("P1→P2", p1, p2, 2),
        ("P2→P3", p2, p3, 3),
        ("P3→P4", p3, p4, 4),
        ("P4→P5", p4, p5, 5),
        ("P5→P6", p5, p6, 6),
        ("P6→P7", p6, p7, 7),
    )

    for label, qa, qb, hold_idx in segments:
        seg, dur = _rest_move(
            qa,
            qb,
            label=label,
            control_frequency=control_frequency,
            duration=None if auto else rest_durations.get(label),
            auto=auto,
            verbose=verbose,
        )
        _append_move(pieces, move_ranges, seg, label)
        segment_durations[label] = dur
        move_samples[label] = int(seg.shape[0])

        if holds[hold_idx] > 0:
            hk = hold_pose(
                qb, holds[hold_idx], control_frequency, include_start=True
            )
            _append_move(pieces, move_ranges, hk, f"hold@{KEYFRAME_NAMES[hold_idx]}")
            hold_appended[hold_idx] = max(int(hk.shape[0]) - 1, 0)

    traj = (
        np.concatenate(pieces, axis=0)
        if pieces
        else np.zeros((0, 14), dtype=np.float64)
    )

    counts = {
        "segment_durations": segment_durations,
        "move_samples": move_samples,
        "move_intervals": {
            k: num_intervals(v, control_frequency) if v > 0 else 0
            for k, v in segment_durations.items()
        },
        "hold_durations": holds,
        "hold_samples_appended": hold_appended,
        "hold_intervals": [
            num_intervals(h, control_frequency) if h > 0 else 0 for h in holds
        ],
        "segment_ranges": move_ranges,
        "total_rows": int(traj.shape[0]),
    }
    return traj, counts


def main() -> None:
    """命令行入口：生成 gesture5 CSV 并打印摘要。

    功能:
      1. 解析 CLI 参数（频率 / hold / 输出路径 / 固定时长开关）
      2. build_keyframes + 限位检查
      3. build_gesture5_trajectory 生成轨迹
      4. validate_trajectory + validate_discrete_vel_acc
      5. 写入 CSV（默认 outputs/traffic_gesture_auto/gesture5_right_wave_auto.csv）
      6. 打印各段时长、hold、总时长、关节姿态

    输入:
      无（从 sys.argv 读 argparse）

    输出:
      None
      副作用: 写 CSV 文件；stdout 打印报告；限位失败时 sys.exit(1)
    """
    parser = argparse.ArgumentParser(
        description="Generate gesture5 right-wave CSV (14-col arms; mirror of gesture3)."
    )
    parser.add_argument("--control-frequency", type=float, default=CONTROL_FREQUENCY)
    parser.add_argument(
        "--fixed-duration",
        action="store_true",
        help="Use legacy fixed durations (default is auto from vel/acc limits).",
    )
    parser.add_argument(
        "--hold-durations",
        type=float,
        nargs=8,
        default=list(DEFAULT_HOLD_DURATIONS),
        metavar=("H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7"),
        help="Hold (s) after P0..P7 (default: 0.02 at every keyframe)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-name", type=str, default=None)
    args = parser.parse_args()

    freq = float(args.control_frequency)
    keyframes = build_keyframes()

    limit_msgs: list[str] = []
    for name, pk in zip(KEYFRAME_NAMES, keyframes, strict=True):
        limit_msgs.extend(check_pose_limits(pk, name))
    if limit_msgs:
        print("ERROR: keyframe exceeds joint limits (not clamped):")
        for m in limit_msgs:
            print(" ", m)
        sys.exit(1)

    assert np.array_equal(keyframes[7], keyframes[0])  # P7==P0

    auto = not args.fixed_duration
    print(
        f"duration mode: {'auto vel/acc' if auto else 'fixed'}  "
        f"(MAX_JOINT_VEL={MAX_JOINT_VEL}, MAX_JOINT_ACC={MAX_JOINT_ACC})"
    )
    print(
        "sequence: P0→P1→P2→P3→P4→P5→P6→P7; "
        "hold=0.02s after each keyframe; left fixed after P1, right waves"
    )

    traj, counts = build_gesture5_trajectory(
        keyframes,
        control_frequency=freq,
        hold_durations=list(args.hold_durations),
        auto=auto,
        rest_durations=None if auto else LEGACY_REST_DURATIONS,
        verbose=True,
    )
    validate_trajectory(traj, keyframes)
    vel_stats = validate_discrete_vel_acc(
        traj,
        dt=1.0 / freq if freq > 0 else DT,
        max_joint_vel=MAX_JOINT_VEL,
        max_joint_acc=MAX_JOINT_ACC,
        joint_names=ARM_JOINT_NAMES,
        segment_ranges=counts.get("segment_ranges"),
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or "gesture5_right_wave_auto.csv"
    out_path = out_dir / out_name
    np.savetxt(out_path, traj, delimiter=",", fmt="%.8f")

    total_duration = (traj.shape[0] - 1) / freq if traj.shape[0] > 1 else 0.0

    print("=== gesture5 CSV generated ===")
    print(f"out_path:          {out_path}")
    print(f"control_frequency: {freq} Hz")
    print("segment durations / samples:")
    for name in SEGMENT_NAMES:
        dur = counts["segment_durations"][name]
        n_samp = counts["move_samples"][name]
        n_int = counts["move_intervals"].get(
            name, num_intervals(dur, freq) if dur > 0 else 0
        )
        print(f"  {name}: {dur:.6f}s  samples={n_samp}  intervals={n_int}")
    print("hold after keyframe / samples appended:")
    for name, dur, n_app, n_int in zip(
        KEYFRAME_NAMES,
        counts["hold_durations"],
        counts["hold_samples_appended"],
        counts["hold_intervals"],
        strict=True,
    ):
        print(f"  {name}: hold={dur:.3f}s  appended={n_app}  intervals={n_int}")
    print(f"CSV total rows:    {counts['total_rows']}")
    print(f"CSV total duration:{total_duration:.4f} s")
    print(
        f"CSV global max |v|/|a|: "
        f"{vel_stats['global_max_velocity']:.6f} rad/s / "
        f"{vel_stats['global_max_acceleration']:.6f} rad/s^2  "
        f"ok={vel_stats['ok']}"
    )
    print("left arm indices:", list(LEFT_ARM_INDICES))
    print("right arm indices:", list(RIGHT_ARM_INDICES))
    for name, pk in zip(KEYFRAME_NAMES, keyframes, strict=True):
        print(f"  {name} L={pk[:7].tolist()}")
        print(f"       R={pk[7:].tolist()}")
    print("CSV columns: 14 = left_arm(7) + right_arm(7), no waist, no header")


if __name__ == "__main__":
    main()
