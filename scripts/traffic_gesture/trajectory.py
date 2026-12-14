"""交通手势 CSV 轨迹生成的共享工具。

提供五次（minimum-jerk）关节空间插值、按速度/加速度上限自动算过渡时间，
以及关键帧/via 点轨迹组装与离散校验。
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Arm-gesture CSV planning limits (used only for transition-time sizing).
# ---------------------------------------------------------------------------
CONTROL_FREQUENCY = 50.0  # Hz，控制频率
DT = 1.0 / CONTROL_FREQUENCY  # s，单控制周期
MAX_JOINT_VEL = 3.0  # rad/s，关节速度上限
MAX_JOINT_ACC = 8.0  # rad/s^2，关节加速度上限
MIN_MOVE_TIME = 0.8  # s，最短运动时间（避免极短段过冲）

# Minimum-jerk peak factors for s(τ)=10τ³-15τ⁴+6τ⁵ on τ∈[0,1]:
#   v_peak = V_PEAK_FACTOR * dq / T
#   a_peak = A_PEAK_FACTOR * dq / T²
V_PEAK_FACTOR = 1.875  # 最大关节速度系数
A_PEAK_FACTOR = 5.7735


def quintic_s(t: np.ndarray | float) -> np.ndarray | float:
    """最小加加速度标量进度：s(0)=0, s(1)=1，端点速度/加速度为 0。

    公式：s(t) = 10 t^3 - 15 t^4 + 6 t^5

    输入
    ----
    t : float | np.ndarray
        归一化时间 τ（通常在 [0, 1]）。

    输出
    ----
    float | np.ndarray
        与 ``t`` 同形状的进度值 s(t)。
    """
    t = np.asarray(t, dtype=np.float64)
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def num_intervals(duration_s: float, control_frequency: float) -> int:
    """把连续时长换算成控制周期（时间间隔）个数。

    输入
    ----
    duration_s : float
        期望时长（秒），须 >= 0。
    control_frequency : float
        控制频率（Hz），须 > 0。

    输出
    ----
    int
        N = max(1, round(duration_s * control_frequency))。
    """
    if duration_s < 0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s}")
    if control_frequency <= 0:
        raise ValueError(f"control_frequency must be > 0, got {control_frequency}")
    return max(1, int(round(duration_s * control_frequency)))


def compute_segment_duration(
    q0: np.ndarray,
    q1: np.ndarray,
    *,
    max_joint_vel: float = MAX_JOINT_VEL,
    max_joint_acc: float = MAX_JOINT_ACC,
    min_move_time: float = MIN_MOVE_TIME,
    control_frequency: float = CONTROL_FREQUENCY,
    joint_names: Sequence[str] | None = None,
    label: str | None = None,
    verbose: bool = True,
) -> float:
    """按速度/加速度上限自动计算 q0→q1 五次过渡时长（不削峰，只拉长 T）。

    先由峰速/峰加公式反推所需时间，再与最短时间取 max，最后 ceil 到整数控制周期。
    P0
    │
    │ Δq = |P1-P0|
    ▼
    P1

    每个关节分别计算：
                ┌─ 速度限制
                │
    Δq ─────────┼────> Tv = 1.875 Δq / vmax
                │
                └─ 加速度限制
                        Ta = sqrt(5.7735 Δq / amax)
    

    14个关节
    │
    ├── Tv 最大值
    │
    └── Ta 最大值
            │
            ▼
    max(MIN_MOVE_TIME,
        Tv_max,
        Ta_max)
            │
            ▼
        T_raw
            │
            │ ceil(T × 50)
            ▼
        整数控制周期
            │
            ▼
        T_actual
    输入
    ----
    q0, q1 : np.ndarray
        起止关节角，形状 (dof,)。
    max_joint_vel, max_joint_acc : float
        关节速度/加速度上限。
    min_move_time : float
        最短运动时间（秒）。
    control_frequency : float
        控制频率（Hz）。
    joint_names : Sequence[str] | None
        关节名，仅用于打印限制关节。
    label : str | None
        段标签，仅用于打印。
    verbose : bool
        是否打印规划信息。

    输出
    ----
    float
        对齐后的时长 T_actual = ceil(T_raw * freq) / freq，可直接给插值函数。
    """
    q0 = np.asarray(q0, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q1, dtype=np.float64).reshape(-1)
    if q0.shape != q1.shape:
        raise ValueError(f"shape mismatch: {q0.shape} vs {q1.shape}")
    if max_joint_vel <= 0 or max_joint_acc <= 0:
        raise ValueError("max_joint_vel and max_joint_acc must be > 0")
    if control_frequency <= 0:
        raise ValueError(f"control_frequency must be > 0, got {control_frequency}")

    dq = np.abs(q1 - q0)
    t_vel = V_PEAK_FACTOR * dq / max_joint_vel
    t_acc = np.sqrt(A_PEAK_FACTOR * dq / max_joint_acc)

    t_vel_max = float(np.max(t_vel)) if dq.size else 0.0
    t_acc_max = float(np.max(t_acc)) if dq.size else 0.0
    i_vel = int(np.argmax(t_vel)) if dq.size else 0
    i_acc = int(np.argmax(t_acc)) if dq.size else 0

    T_raw = max(float(min_move_time), t_vel_max, t_acc_max)
    num_steps = max(1, int(math.ceil(T_raw * control_frequency - 1e-12)))
    T_actual = num_steps / control_frequency

    if T_raw <= float(min_move_time) + 1e-15:
        limiting = "MIN_MOVE_TIME"
        limit_joint_i = int(np.argmax(dq)) if dq.size else 0
    elif t_vel_max >= t_acc_max:
        limiting = "velocity"
        limit_joint_i = i_vel
    else:
        limiting = "acceleration"
        limit_joint_i = i_acc

    if joint_names is not None and 0 <= limit_joint_i < len(joint_names):
        limit_joint = joint_names[limit_joint_i]
    else:
        limit_joint = f"joint[{limit_joint_i}]"

    if verbose:
        seg = label or "segment"
        print(f"{seg}")
        print(f"  max |dq| = {float(np.max(dq)) if dq.size else 0.0:.6f} rad")
        print(f"  duration from velocity limit = {t_vel_max:.6f} s")
        print(f"  duration from acceleration limit = {t_acc_max:.6f} s")
        print(f"  final duration = {T_actual:.6f} s")
        print(f"  frames = {num_steps + 1}  (intervals/steps = {num_steps})")
        print(f"  limiting joint = {limit_joint}")
        print(f"  limiting constraint = {limiting}")

    return float(T_actual)


def interpolate_quintic(
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration_s: float,
    control_frequency: float,
) -> np.ndarray:
    """静止到静止的五次插值：从 q_start 平滑过渡到 q_end。

    输入
    ----
    q_start, q_end : np.ndarray
        起止关节角，形状 (dof,)。
    duration_s : float
        期望运动时长（秒）。
    control_frequency : float
        控制频率（Hz）。

    输出
    ----
    np.ndarray
        形状 (N+1, dof)，含两端；N = round(duration_s * freq)；
        实际时长为 N / control_frequency。
    """
    q_start = np.asarray(q_start, dtype=np.float64).reshape(-1)
    q_end = np.asarray(q_end, dtype=np.float64).reshape(-1)
    if q_start.shape != q_end.shape:
        raise ValueError(f"shape mismatch: {q_start.shape} vs {q_end.shape}")

    n = num_intervals(duration_s, control_frequency)
    # u in [0, 1] inclusive
    u = np.linspace(0.0, 1.0, n + 1)
    s = quintic_s(u)[:, None]
    return q_start[None, :] + s * (q_end - q_start)[None, :]


def snap_duration_to_control(
    duration_s: float,
    control_frequency: float = CONTROL_FREQUENCY,
) -> float:
    """把时长向上取整到整数个控制周期。

    输入
    ----
    duration_s : float
        原始时长（秒），须 >= 0。
    control_frequency : float
        控制频率（Hz），须 > 0。

    输出
    ----
    float
        N / control_frequency，其中 N = max(1, ceil(duration_s * freq))。
    """
    if duration_s < 0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s}")
    if control_frequency <= 0:
        raise ValueError(f"control_frequency must be > 0, got {control_frequency}")
    num_steps = max(1, int(math.ceil(float(duration_s) * control_frequency - 1e-12)))
    return num_steps / control_frequency


def interpolate_quintic_bc(
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration_s: float,
    control_frequency: float,
    *,
    v_start: np.ndarray | float | None = None,
    v_end: np.ndarray | float | None = None,
    a_start: np.ndarray | float | None = None,
    a_end: np.ndarray | float | None = None,
) -> np.ndarray:
    """带任意端点速度/加速度的五次 Hermite 插值（每关节独立）。

    边界条件在 t=0 与 t=T（时长由 ``num_intervals`` 对齐）指定 q, qd, qdd。
    速度/加速度全为 0 时退化为 ``interpolate_quintic``。

    输入
    ----
    q_start, q_end : np.ndarray
        起止关节角，形状 (dof,)。
    duration_s : float
        期望运动时长（秒）。
    control_frequency : float
        控制频率（Hz）。
    v_start, v_end : np.ndarray | float | None
        端点速度；None→0；标量→广播到所有关节；或 (dof,)。
    a_start, a_end : np.ndarray | float | None
        端点加速度；语义同速度。

    输出
    ----
    np.ndarray
        形状 (N+1, dof)，含两端采样点。
    """
    q0 = np.asarray(q_start, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q_end, dtype=np.float64).reshape(-1)
    if q0.shape != q1.shape:
        raise ValueError(f"shape mismatch: {q0.shape} vs {q1.shape}")
    dof = q0.size

    def _as_dof(x: np.ndarray | float | None, default: float) -> np.ndarray:
        if x is None:
            return np.full(dof, default, dtype=np.float64)
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            return np.full(dof, float(arr[0]), dtype=np.float64)
        if arr.size != dof:
            raise ValueError(f"expected {dof} dofs, got {arr.size}")
        return arr

    v0 = _as_dof(v_start, 0.0)
    v1 = _as_dof(v_end, 0.0)
    a0 = _as_dof(a_start, 0.0)
    a1 = _as_dof(a_end, 0.0)

    n = num_intervals(duration_s, control_frequency)
    T = n / control_frequency
    tau = np.linspace(0.0, 1.0, n + 1)
    tau2 = tau * tau
    tau3 = tau2 * tau
    tau4 = tau3 * tau
    tau5 = tau4 * tau

    # Quintic Hermite basis on τ∈[0,1]
    h00 = 1.0 - 10.0 * tau3 + 15.0 * tau4 - 6.0 * tau5
    h10 = T * (tau - 6.0 * tau3 + 8.0 * tau4 - 3.0 * tau5)
    h20 = (T * T) * (0.5 * tau2 - 1.5 * tau3 + 1.5 * tau4 - 0.5 * tau5)
    h01 = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5
    h11 = T * (-4.0 * tau3 + 7.0 * tau4 - 3.0 * tau5)
    h21 = (T * T) * (0.5 * tau3 - tau4 + 0.5 * tau5)

    return (
        h00[:, None] * q0[None, :]
        + h10[:, None] * v0[None, :]
        + h20[:, None] * a0[None, :]
        + h01[:, None] * q1[None, :]
        + h11[:, None] * v1[None, :]
        + h21[:, None] * a1[None, :]
    )


def compute_via_velocity(
    q0: np.ndarray,
    q_via: np.ndarray,
    q1: np.ndarray,
    T01: float,
    T12: float,
    *,
    dq_eps: float = 1e-9,
    flat_after_soft: float = 0.2,
) -> np.ndarray:
    """由两段弦速度估计 via 点每关节速度，并对平坦关节做防过冲修正。

    默认弦公式：
      v_via = 0.5 * ((q_via-q0)/T01 + (q1-q_via)/T12)

    混合规则 (scheme A)：
      - 进入 via 几乎不动 (|q_via-q0| < dq_eps)：v_via = 0
      - 离开 via 几乎不动：用软化第一段速度 flat_after_soft * (q_via-q0)/T01
      - 否则：完整弦公式

    输入
    ----
    q0, q_via, q1 : np.ndarray
        起点、via、终点关节角，形状均为 (dof,)。
    T01, T12 : float
        q0→via、via→q1 两段时长（秒），须 > 0。
    dq_eps : float
        判定关节位移为“平坦”的阈值。
    flat_after_soft : float
        离开 via 平坦时的软化系数，范围 [0, 1]。

    输出
    ----
    np.ndarray
        形状 (dof,)，via 点每关节速度。
    """
    q0 = np.asarray(q0, dtype=np.float64).reshape(-1)
    q_via = np.asarray(q_via, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q1, dtype=np.float64).reshape(-1)
    if q0.shape != q_via.shape or q_via.shape != q1.shape:
        raise ValueError("q0/q_via/q1 shape mismatch")
    if T01 <= 0 or T12 <= 0:
        raise ValueError(f"T01 and T12 must be > 0, got {T01}, {T12}")
    if not (0.0 <= flat_after_soft <= 1.0):
        raise ValueError(f"flat_after_soft must be in [0,1], got {flat_after_soft}")

    dq01 = q_via - q0
    dq12 = q1 - q_via
    v_chord = 0.5 * (dq01 / T01 + dq12 / T12)
    v_soft = flat_after_soft * (dq01 / T01)

    flat_into = np.abs(dq01) < dq_eps
    flat_after = np.abs(dq12) < dq_eps
    v_via = np.where(flat_into, 0.0, np.where(flat_after, v_soft, v_chord))
    return v_via



def _discrete_peak_vel_acc(traj: np.ndarray, dt: float) -> tuple[float, float]:
    """对离散轨迹差分，得到全局峰值速度与加速度（内部工具）。

    输入
    ----
    traj : np.ndarray
        离散轨迹，形状 (T, dof)。
    dt : float
        采样间隔（秒）。

    输出
    ----
    tuple[float, float]
        (peak_v, peak_a)：全局 max|v| 与 max|a|；帧数 < 2 时返回 (0.0, 0.0)。
    """
    traj = np.asarray(traj, dtype=np.float64)
    if traj.shape[0] < 2:
        return 0.0, 0.0
    vel = np.diff(traj, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt if vel.shape[0] >= 2 else np.zeros((0, traj.shape[1]))
    vmax = float(np.max(np.abs(vel))) if vel.size else 0.0
    amax = float(np.max(np.abs(acc))) if acc.size else 0.0
    return vmax, amax


def interpolate_quintic_via_continuous(
    q0: np.ndarray,
    q_via: np.ndarray,
    q1: np.ndarray,
    *,
    control_frequency: float = CONTROL_FREQUENCY,
    max_joint_vel: float = MAX_JOINT_VEL,
    max_joint_acc: float = MAX_JOINT_ACC,
    min_move_time: float = MIN_MOVE_TIME,
    joint_names: Sequence[str] | None = None,
    label: str = "via-continuous",
    verbose: bool = True,
    tol: float = 1e-6,
    max_iters: int = 30,
) -> tuple[np.ndarray, dict]:
    """两段五次曲线过 via 点，保证 q/qd 连续（每关节混合 via 速度）。

    边界条件 (scheme A)：
      start (q0): v=0, a=0
      via:        v=自动估计（每关节）；a=0；不停顿
      end (q1):   v=0, a=0

    via 速度基于弦速度；若离散 50 Hz 轨迹仍超速/超加，则同时拉长两段时长
    并重新生成（不 clip q/qd/qdd）。共享 via 端点只保留一次。

    输入
    ----
    q0, q_via, q1 : np.ndarray
        起点、via、终点姿态，形状 (dof,)。
    control_frequency : float
        控制频率（Hz）。
    max_joint_vel, max_joint_acc : float
        速度/加速度上限。
    min_move_time : float
        每段最短运动时间。
    joint_names : Sequence[str] | None
        关节名，仅用于打印。
    label : str
        打印标签前缀。
    verbose : bool
        是否打印迭代信息。
    tol : float
        判定是否超限的容差。
    max_iters : int
        拉长时间的最大迭代次数。

    输出
    ----
    traj : np.ndarray
        形状 (T, dof) 的完整轨迹（via 端点只出现一次）。
    info : dict
        含 T01/T12、intervals/samples、via_scale、v_via、peak_velocity、
        peak_acceleration、ok 等元信息。
    """
    q0 = np.asarray(q0, dtype=np.float64).reshape(-1)
    q_via = np.asarray(q_via, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q1, dtype=np.float64).reshape(-1)

    T01 = compute_segment_duration(
        q0,
        q_via,
        max_joint_vel=max_joint_vel,
        max_joint_acc=max_joint_acc,
        min_move_time=min_move_time,
        control_frequency=control_frequency,
        joint_names=joint_names,
        label=f"{label}  (init rest-to-rest guess q0->via)",
        verbose=verbose,
    )
    T12 = compute_segment_duration(
        q_via,
        q1,
        max_joint_vel=max_joint_vel,
        max_joint_acc=max_joint_acc,
        min_move_time=min_move_time,
        control_frequency=control_frequency,
        joint_names=joint_names,
        label=f"{label}  (init rest-to-rest guess via->q1)",
        verbose=verbose,
    )

    dt = 1.0 / control_frequency
    traj = np.zeros((0, q0.size), dtype=np.float64)
    v_via = np.zeros_like(q0)
    via_scale = 1.0
    peak_v = 0.0
    peak_a = 0.0
    ok = False

    for it in range(max_iters):
        T01 = snap_duration_to_control(T01, control_frequency)
        T12 = snap_duration_to_control(T12, control_frequency)

        v_via_raw = compute_via_velocity(q0, q_via, q1, T01, T12)
        vmax_via = float(np.max(np.abs(v_via_raw))) if v_via_raw.size else 0.0
        via_scale = 1.0
        if vmax_via > max_joint_vel:
            via_scale = max_joint_vel / vmax_via
        v_via = v_via_raw * via_scale

        seg01 = interpolate_quintic_bc(
            q0,
            q_via,
            T01,
            control_frequency,
            v_start=0.0,
            v_end=v_via,
            a_start=0.0,
            a_end=0.0,
        )
        seg12 = interpolate_quintic_bc(
            q_via,
            q1,
            T12,
            control_frequency,
            v_start=v_via,
            v_end=0.0,
            a_start=0.0,
            a_end=0.0,
        )
        # Drop duplicate via sample (no extra 0.02 s dwell).
        traj = concatenate_segments(seg01, seg12)
        peak_v, peak_a = _discrete_peak_vel_acc(traj, dt)

        if verbose:
            print(
                f"{label}  iter={it}  T01={T01:.6f}s  T12={T12:.6f}s  "
                f"via_scale={via_scale:.6f}  "
                f"max|v_via|={float(np.max(np.abs(v_via))):.6f}  "
                f"peak_v={peak_v:.6f}  peak_a={peak_a:.6f}"
            )

        if peak_v <= max_joint_vel + tol and peak_a <= max_joint_acc + tol:
            ok = True
            break

        fv = peak_v / max_joint_vel if peak_v > max_joint_vel else 1.0
        fa = math.sqrt(peak_a / max_joint_acc) if peak_a > max_joint_acc else 1.0
        factor = max(fv, fa, 1.05)
        T01 *= factor
        T12 *= factor
        if verbose:
            print(
                f"{label}  over limit → stretch durations by {factor:.4f} "
                f"(no q/qd/qdd clip)"
            )

    if not ok:
        raise RuntimeError(
            f"{label}: failed to satisfy vel/acc limits after {max_iters} duration "
            f"stretches (peak_v={peak_v}, peak_a={peak_a})"
        )

    n01 = num_intervals(T01, control_frequency)
    n12 = num_intervals(T12, control_frequency)
    info = {
        "T01": float(T01),
        "T12": float(T12),
        "intervals_01": n01,
        "intervals_12": n12,
        "samples_01": n01 + 1,
        "samples_12": n12 + 1,
        "samples_total": int(traj.shape[0]),
        "via_scale": float(via_scale),
        "v_via": v_via.copy(),
        "peak_velocity": float(peak_v),
        "peak_acceleration": float(peak_a),
        "ok": True,
    }
    if verbose:
        print(
            f"{label}  OK  T01={T01:.6f}s ({n01} steps)  "
            f"T12={T12:.6f}s ({n12} steps)  rows={traj.shape[0]}  "
            f"(via endpoint kept once)"
        )
    return traj, info


def validate_discrete_vel_acc(
    traj: np.ndarray,
    *,
    dt: float = DT,
    max_joint_vel: float = MAX_JOINT_VEL,
    max_joint_acc: float = MAX_JOINT_ACC,
    joint_names: Sequence[str] | None = None,
    segment_ranges: Sequence[tuple[str, int, int]] | None = None,
    tol: float = 1e-6,
) -> dict[str, float | bool]:
    """校验离散轨迹是否满足速度/加速度上限，并打印每关节统计。

    ``segment_ranges`` 形如 ``(label, start_row, end_row_exclusive)``，
    仅用于把超限归因到某一运动段。

    输入
    ----
    traj : np.ndarray
        离散轨迹，形状 (T, dof)，至少 2 帧。
    dt : float
        采样间隔（秒），默认 DT。
    max_joint_vel, max_joint_acc : float
        速度/加速度上限。
    joint_names : Sequence[str] | None
        关节名；长度须等于 dof，否则用 joint[i]。
    segment_ranges : Sequence[tuple[str, int, int]] | None
        运动段行范围，用于 WARNING 归因。
    tol : float
        超限判定容差。

    输出
    ----
    dict
        global_max_velocity, global_max_acceleration, ok。
        副作用：向 stdout 打印明细与 WARNING。
    """
    traj = np.asarray(traj, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[0] < 2:
        print("vel/acc validation: skipped (need >= 2 frames)")
        return {
            "global_max_velocity": 0.0,
            "global_max_acceleration": 0.0,
            "ok": True,
        }

    dof = traj.shape[1]
    names = (
        list(joint_names)
        if joint_names is not None and len(joint_names) == dof
        else [f"joint[{i}]" for i in range(dof)]
    )

    velocity = np.diff(traj, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt

    print("=== discrete trajectory vel/acc validation ===")
    print(f"dt = {dt:.6f} s  tol = {tol:g}")
    joint_vmax: list[float] = []
    joint_amax: list[float] = []
    for j, name in enumerate(names):
        vmax = float(np.max(np.abs(velocity[:, j])))
        amax = float(np.max(np.abs(acceleration[:, j]))) if acceleration.size else 0.0
        joint_vmax.append(vmax)
        joint_amax.append(amax)
        print(f"{name}")
        print(f"  max_abs_velocity = {vmax:.8f} rad/s")
        print(f"  max_abs_acceleration = {amax:.8f} rad/s^2")

    g_vmax = float(max(joint_vmax)) if joint_vmax else 0.0
    g_amax = float(max(joint_amax)) if joint_amax else 0.0
    print(f"global max velocity = {g_vmax:.8f} rad/s")
    print(f"global max acceleration = {g_amax:.8f} rad/s^2")

    ok = True

    def _segment_for_row(row: int) -> str:
        if not segment_ranges:
            return "unknown"
        for label, lo, hi in segment_ranges:
            if lo <= row < hi:
                return label
        return "unknown/hold"

    # Velocity: velocity[i] is between traj[i] and traj[i+1]
    over_v = np.argwhere(np.abs(velocity) > max_joint_vel + tol)
    for i, j in over_v:
        ok = False
        actual = float(abs(velocity[i, j]))
        print(
            "WARNING: velocity limit exceeded\n"
            f"  segment = {_segment_for_row(int(i))}\n"
            f"  joint = {names[j]}\n"
            f"  actual max velocity = {actual:.8f} rad/s\n"
            f"  limit = {max_joint_vel} rad/s\n"
            f"  frames = {int(i)}->{int(i) + 1}"
        )

    # Acceleration: acceleration[i] spans traj[i]..traj[i+2]
    over_a = np.argwhere(np.abs(acceleration) > max_joint_acc + tol)
    for i, j in over_a:
        ok = False
        actual = float(abs(acceleration[i, j]))
        print(
            "WARNING: acceleration limit exceeded\n"
            f"  segment = {_segment_for_row(int(i))}\n"
            f"  joint = {names[j]}\n"
            f"  actual max acceleration = {actual:.8f} rad/s^2\n"
            f"  limit = {max_joint_acc} rad/s^2\n"
            f"  frames ≈ {int(i)}..{int(i) + 2}"
        )

    if ok:
        print(
            f"OK: all joints within "
            f"vel<={max_joint_vel} rad/s and acc<={max_joint_acc} rad/s^2 "
            f"(tol={tol:g})"
        )
    return {
        "global_max_velocity": g_vmax,
        "global_max_acceleration": g_amax,
        "ok": ok,
    }

def hold_pose(
    q: np.ndarray,
    duration_s: float,
    control_frequency: float,
    *,
    include_start: bool = True,
) -> np.ndarray:
    """在给定姿态上保持约 duration_s。

    输入
    ----
    q : np.ndarray
        保持的关节角，形状 (dof,)。
    duration_s : float
        保持时长（秒）。
    control_frequency : float
        控制频率（Hz）。
    include_start : bool
        True → 返回 (N+1, dof)（含起始帧）；
        False → 返回 (N, dof)（前一段已以 q 结束时用）。

    输出
    ----
    np.ndarray
        常数姿态轨迹；count<=0 时返回空数组 (0, dof)。
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    n = num_intervals(duration_s, control_frequency)
    count = n + 1 if include_start else n
    if count <= 0:
        return np.zeros((0, q.size), dtype=np.float64)
    return np.repeat(q[None, :], count, axis=0)


def concatenate_segments(*segments: np.ndarray) -> np.ndarray:
    """拼接多段轨迹；相邻段首尾相同则丢掉新段首帧，避免重复采样。

    输入
    ----
    *segments : np.ndarray
        若干段轨迹，每段形状 (T_i, dof) 或 1D 单帧 (dof,)。

    输出
    ----
    np.ndarray
        拼好的 (T, dof)；无有效段时返回 (0, 0)。
    """
    cleaned: list[np.ndarray] = []
    for seg in segments:
        seg = np.asarray(seg, dtype=np.float64)
        if seg.ndim == 1:
            seg = seg[None, :]
        if seg.size == 0:
            continue
        if not cleaned:
            cleaned.append(seg)
            continue
        # Drop first frame of new segment if it matches previous end.
        if np.allclose(cleaned[-1][-1], seg[0], rtol=0.0, atol=1e-12):
            if seg.shape[0] == 1:
                continue
            cleaned.append(seg[1:])
        else:
            cleaned.append(seg)
    if not cleaned:
        return np.zeros((0, 0), dtype=np.float64)
    return np.concatenate(cleaned, axis=0)


def _append_segment_with_range(
    pieces: list[np.ndarray],
    ranges: list[tuple[str, int, int]],
    seg: np.ndarray,
    label: str,
    *,
    is_move: bool,
) -> None:
    """按 ``concatenate_segments`` 规则追加一段，并在运动段时记录行范围。

    输入
    ----
    pieces : list[np.ndarray]
        已累积的轨迹片段列表（原地修改）。
    ranges : list[tuple[str, int, int]]
        运动段行范围列表（原地修改）。
    seg : np.ndarray
        待追加段，形状 (T, dof) 或 (dof,)。
    label : str
        段标签。
    is_move : bool
        True 时向 ranges 追加 (label, start, end)。

    输出
    ----
    None
        通过修改 pieces / ranges 产生副作用。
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
            # Shared endpoint already present; appended rows start at previous end.
            start = start - 1
            pieces.append(seg[1:])
            end = int(sum(p.shape[0] for p in pieces))
        else:
            pieces.append(seg)
            end = int(sum(p.shape[0] for p in pieces))
    if is_move:
        ranges.append((label, start, end))


def build_default_key_default(
    q_default: np.ndarray,
    q_key: np.ndarray,
    *,
    move_to_key_duration: float | None,
    hold_duration: float,
    move_to_default_duration: float | None,
    control_frequency: float,
    joint_names: Sequence[str] | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """组装 default → key（五次）→ hold → default（五次）轨迹。

    运动时长为 None 时由 ``compute_segment_duration`` 按速/加限自动计算；
    显式 float 原样使用。hold 时长永不自动计算。

    输入
    ----
    q_default, q_key : np.ndarray
        默认姿态与关键姿态，形状 (dof,)。
    move_to_key_duration : float | None
        default→key 时长；None 表示自动算。
    hold_duration : float
        在 key 处保持时长（秒）。
    move_to_default_duration : float | None
        key→default 时长；None 表示自动算。
    control_frequency : float
        控制频率（Hz）。
    joint_names : Sequence[str] | None
        关节名，仅用于自动算时长时的打印。
    verbose : bool
        是否打印规划信息。

    输出
    ----
    traj : np.ndarray
        完整轨迹，形状 (T, dof)。
    counts : dict
        各段时长/样本数、segment_ranges、total_rows 等统计。
    """
    q_default = np.asarray(q_default, dtype=np.float64).reshape(-1)
    q_key = np.asarray(q_key, dtype=np.float64).reshape(-1)

    if move_to_key_duration is None:
        move_to_key_duration = compute_segment_duration(
            q_default,
            q_key,
            control_frequency=control_frequency,
            joint_names=joint_names,
            label="default -> key",
            verbose=verbose,
        )
    if move_to_default_duration is None:
        move_to_default_duration = compute_segment_duration(
            q_key,
            q_default,
            control_frequency=control_frequency,
            joint_names=joint_names,
            label="key -> default",
            verbose=verbose,
        )

    move_to_key_duration = float(move_to_key_duration)
    move_to_default_duration = float(move_to_default_duration)

    seg_to_key = interpolate_quintic(
        q_default, q_key, move_to_key_duration, control_frequency
    )
    # Include the arrival key as hold[0]; concatenate_segments drops that duplicate.
    # Remaining hold frames span hold_duration at control_frequency.
    seg_hold = hold_pose(
        q_key, hold_duration, control_frequency, include_start=True
    )
    seg_to_default = interpolate_quintic(
        q_key, q_default, move_to_default_duration, control_frequency
    )

    pieces: list[np.ndarray] = []
    move_ranges: list[tuple[str, int, int]] = []
    _append_segment_with_range(
        pieces, move_ranges, seg_to_key, "default -> key", is_move=True
    )
    _append_segment_with_range(
        pieces, move_ranges, seg_hold, "hold@key", is_move=False
    )
    _append_segment_with_range(
        pieces, move_ranges, seg_to_default, "key -> default", is_move=True
    )
    traj = np.concatenate(pieces, axis=0) if pieces else np.zeros((0, 0))

    # Effective hold rows after dropping the shared arrival endpoint.
    hold_appended = max(int(seg_hold.shape[0]) - 1, 0)
    return_appended = max(int(seg_to_default.shape[0]) - 1, 0)
    counts = {
        "move_to_key_duration": move_to_key_duration,
        "move_to_default_duration": move_to_default_duration,
        "move_to_key_samples": int(seg_to_key.shape[0]),
        "hold_samples_appended": hold_appended,
        "move_to_default_samples": int(seg_to_default.shape[0]),
        "move_to_default_samples_appended": return_appended,
        "move_to_key_intervals": num_intervals(move_to_key_duration, control_frequency),
        "hold_intervals": num_intervals(hold_duration, control_frequency),
        "move_to_default_intervals": num_intervals(
            move_to_default_duration, control_frequency
        ),
        "segment_ranges": move_ranges,
        "total_rows": int(traj.shape[0]),
    }
    return traj, counts


def build_keyframe_trajectory(
    keyframes: list[np.ndarray] | np.ndarray,
    segment_durations: list[float] | None,
    *,
    control_frequency: float,
    hold_durations: list[float] | None = None,
    joint_names: Sequence[str] | None = None,
    segment_labels: Sequence[str] | None = None,
    auto_duration: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """按关键帧序列做五次插值，并可在每个关键帧后 hold。

    输入
    ----
    keyframes : list[np.ndarray] | np.ndarray
        关键帧序列，长度 K (>= 2)；每个姿态形状 (dof,)。
    segment_durations : list[float] | None
        长度 K-1，keyframes[i]→keyframes[i+1] 的运动时长。
        None（或 auto_duration=True）时用 ``compute_segment_duration`` 自动算。
    control_frequency : float
        控制频率（Hz）。
    hold_durations : list[float] | None
        长度 K。hold_durations[i] 为到达关键帧 i 后的保持时间；
        [0] 为出发前 hold，[-1] 为终点 hold。None → 全 0（无 hold）。
        hold=0 不加额外帧。hold 永不按速/加限自动算。
    joint_names : Sequence[str] | None
        关节名，仅用于自动算时长时的打印。
    segment_labels : Sequence[str] | None
        长度 K-1 的运动段标签；None 时用 "P{i} -> P{i+1}"。
    auto_duration : bool
        True 时强制自动算各段运动时长。
    verbose : bool
        是否打印规划信息。

    输出
    ----
    traj : np.ndarray
        完整轨迹，形状 (T, dof)。
    counts : dict
        num_keyframes、segment_durations、move/hold 样本与 interval、
        segment_ranges、total_rows 等。
    """
    kfs = [np.asarray(q, dtype=np.float64).reshape(-1) for q in keyframes]
    k = len(kfs)
    if k < 2:
        raise ValueError(f"need >= 2 keyframes, got {k}")
    if hold_durations is None:
        holds = [0.0] * k
    else:
        holds = [float(h) for h in hold_durations]
        if len(holds) != k:
            raise ValueError(f"hold_durations length must be {k}, got {len(holds)}")

    dof = kfs[0].size
    for i, q in enumerate(kfs):
        if q.size != dof:
            raise ValueError(f"keyframe {i} dof={q.size}, expected {dof}")

    labels: list[str]
    if segment_labels is None:
        labels = [f"P{i} -> P{i + 1}" for i in range(k - 1)]
    else:
        labels = [str(s) for s in segment_labels]
        if len(labels) != k - 1:
            raise ValueError(
                f"segment_labels length must be {k - 1}, got {len(labels)}"
            )

    use_auto = auto_duration or segment_durations is None
    durations: list[float]
    if use_auto:
        durations = []
        for i in range(k - 1):
            durations.append(
                compute_segment_duration(
                    kfs[i],
                    kfs[i + 1],
                    control_frequency=control_frequency,
                    joint_names=joint_names,
                    label=labels[i],
                    verbose=verbose,
                )
            )
    else:
        assert segment_durations is not None
        if len(segment_durations) != k - 1:
            raise ValueError(
                f"segment_durations length must be {k - 1}, got {len(segment_durations)}"
            )
        durations = [float(d) for d in segment_durations]

    pieces: list[np.ndarray] = []
    move_ranges: list[tuple[str, int, int]] = []
    move_samples: list[int] = []
    hold_appended: list[int] = []

    # Optional hold at the very first keyframe (before any motion).
    if holds[0] > 0:
        seg0 = hold_pose(kfs[0], holds[0], control_frequency, include_start=True)
        _append_segment_with_range(
            pieces, move_ranges, seg0, "hold@P0", is_move=False
        )
        hold_appended.append(int(seg0.shape[0]))
    else:
        hold_appended.append(0)

    for i in range(k - 1):
        move = interpolate_quintic(
            kfs[i], kfs[i + 1], float(durations[i]), control_frequency
        )
        _append_segment_with_range(
            pieces, move_ranges, move, labels[i], is_move=True
        )
        move_samples.append(int(move.shape[0]))

        # Hold at arrival keyframe i+1 (exclude duplicate arrival via concatenate).
        if holds[i + 1] > 0:
            hseg = hold_pose(
                kfs[i + 1], holds[i + 1], control_frequency, include_start=True
            )
            _append_segment_with_range(
                pieces, move_ranges, hseg, f"hold@P{i + 1}", is_move=False
            )
            # After concatenate drops the shared endpoint, appended count is N.
            hold_appended.append(max(int(hseg.shape[0]) - 1, 0))
        else:
            hold_appended.append(0)

    traj = np.concatenate(pieces, axis=0) if pieces else np.zeros((0, 0))
    counts = {
        "num_keyframes": k,
        "segment_durations": durations,
        "move_samples": move_samples,
        "move_intervals": [
            num_intervals(float(d), control_frequency) for d in durations
        ],
        "hold_durations": holds,
        "hold_samples_appended": hold_appended,
        "hold_intervals": [
            num_intervals(h, control_frequency) if h > 0 else 0 for h in holds
        ],
        "segment_ranges": move_ranges,
        "total_rows": int(traj.shape[0]),
    }
    return traj, counts

