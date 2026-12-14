"""Cartesian horizontal-arc interpolation for G1 right arm (MuJoCo FK + IK).

Strategy (fast):
  1. IK a small set of wrist waypoints on a horizontal-plane arc (once).
  2. Densely resample that joint path in time; stretch duration until
     discrete vel/acc limits are met — no re-IK on stretch.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from trajectory import (
    CONTROL_FREQUENCY,
    MAX_JOINT_ACC,
    MAX_JOINT_VEL,
    MIN_MOVE_TIME,
    compute_segment_duration,
    num_intervals,
    snap_duration_to_control,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Robot-only XML is much lighter than scene_g1.xml (no floor/extra assets needed).
_DEFAULT_XML = _REPO_ROOT / "src" / "assets" / "robots" / "unitree_g1" / "xmls" / "g1.xml"

RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(
    n.replace("right_", "left_") for n in RIGHT_ARM_JOINT_NAMES
)

_RIGHT_LIMITS = np.array(
    [
        (-3.0892, 2.6704),
        (-2.2515, 1.5882),
        (-2.618, 2.618),
        (-1.0472, 2.0944),
        (-1.97222, 1.97222),
        (-1.61443, 1.61443),
        (-1.61443, 1.61443),
    ],
    dtype=np.float64,
)


class _ArmFKIK:
    """Lazy MuJoCo model for right-arm wrist FK / position IK."""

    def __init__(self, scene_xml: Path = _DEFAULT_XML):
        import mujoco

        if not scene_xml.is_file():
            raise FileNotFoundError(scene_xml)
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.qpos_map: dict[str, int] = {}
        for j in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name:
                self.qpos_map[name] = int(self.model.jnt_qposadr[j])
        for name in RIGHT_ARM_JOINT_NAMES + LEFT_ARM_JOINT_NAMES:
            if name not in self.qpos_map:
                raise KeyError(f"joint missing in model: {name}")
        self.wrist_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"
        )
        self.shoulder_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_roll_link"
        )
        if self.wrist_body < 0 or self.shoulder_body < 0:
            raise RuntimeError("right wrist/shoulder body not found")

    def _apply_arms(self, q_left: np.ndarray, q_right: np.ndarray) -> None:
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[0:3] = np.array([0.0, 0.0, 0.8])
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        for name, val in zip(LEFT_ARM_JOINT_NAMES, q_left, strict=True):
            self.data.qpos[self.qpos_map[name]] = float(val)
        for name, val in zip(RIGHT_ARM_JOINT_NAMES, q_right, strict=True):
            self.data.qpos[self.qpos_map[name]] = float(val)
        self.mujoco.mj_forward(self.model, self.data)

    def wrist_and_shoulder(
        self, q_left: np.ndarray, q_right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._apply_arms(q_left, q_right)
        return (
            self.data.xpos[self.wrist_body].copy(),
            self.data.xpos[self.shoulder_body].copy(),
        )

    def ik_wrist(
        self,
        q_left: np.ndarray,
        q_right_seed: np.ndarray,
        target_wrist: np.ndarray,
        *,
        free_mask: np.ndarray | None = None,
        q_prior: np.ndarray | None = None,
        prior_w: float = 0.05,
    ) -> np.ndarray:
        """Position IK. By default only shoulder+elbow (0..3) are free.

        Wrist DOFs stay at ``q_prior`` (or seed) so redundant roll flips cannot
        create huge discrete accelerations.
        """
        from scipy.optimize import least_squares

        lo = _RIGHT_LIMITS[:, 0]
        hi = _RIGHT_LIMITS[:, 1]
        seed = np.clip(np.asarray(q_right_seed, dtype=np.float64).reshape(7), lo, hi)
        prior = (
            np.clip(np.asarray(q_prior, dtype=np.float64).reshape(7), lo, hi)
            if q_prior is not None
            else seed.copy()
        )
        if free_mask is None:
            free_mask = np.array([True, True, True, True, False, False, False])
        free_idx = np.flatnonzero(free_mask)
        if free_idx.size == 0:
            return prior.copy()

        x0 = seed[free_idx]
        b_lo = lo[free_idx]
        b_hi = hi[free_idx]

        def residual(x: np.ndarray) -> np.ndarray:
            q = prior.copy()
            q[free_idx] = x
            self._apply_arms(q_left, q)
            pos_err = self.data.xpos[self.wrist_body] - target_wrist
            if prior_w > 0:
                return np.concatenate([pos_err, prior_w * (x - prior[free_idx])])
            return pos_err

        sol = least_squares(
            residual,
            x0,
            bounds=(b_lo, b_hi),
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
            max_nfev=60,
        )
        q = prior.copy()
        q[free_idx] = sol.x
        return np.clip(q, lo, hi)


_FKIK: _ArmFKIK | None = None


def _get_fkik() -> _ArmFKIK:
    global _FKIK
    if _FKIK is None:
        _FKIK = _ArmFKIK()
    return _FKIK


def _rot_xy(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0], dtype=np.float64)


def _signed_angle_xy(a: np.ndarray, b: np.ndarray) -> float:
    return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])


def horizontal_arc_wrist_targets(
    wrist0: np.ndarray,
    wrist1: np.ndarray,
    shoulder: np.ndarray,
    n: int,
    *,
    z_mode: str = "hold_start",
) -> np.ndarray:
    """Sample wrist targets on a horizontal-plane arc from wrist0 to wrist1.

    z_mode:
      - hold_start: keep z = wrist0_z (strict horizontal plane of the start pose)
      - lerp: linearly blend z between start and end
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    w0 = np.asarray(wrist0, dtype=np.float64).reshape(3)
    w1 = np.asarray(wrist1, dtype=np.float64).reshape(3)
    s = np.asarray(shoulder, dtype=np.float64).reshape(3)

    v0 = w0 - s
    v1 = w1 - s
    r0 = float(np.linalg.norm(v0[:2]))
    r1 = float(np.linalg.norm(v1[:2]))
    if r0 < 1e-4 or r1 < 1e-4:
        targets = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            t = i / (n - 1)
            p = (1.0 - t) * w0 + t * w1
            p[2] = w0[2] if z_mode == "hold_start" else (1.0 - t) * w0[2] + t * w1[2]
            targets[i] = p
        return targets

    u0 = np.array([v0[0] / r0, v0[1] / r0, 0.0])
    u1 = np.array([v1[0] / r1, v1[1] / r1, 0.0])
    ang = _signed_angle_xy(u0, u1)

    targets = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        t = i / (n - 1)
        r = (1.0 - t) * r0 + t * r1
        dir_xy = _rot_xy(u0, t * ang)
        z = w0[2] if z_mode == "hold_start" else (1.0 - t) * w0[2] + t * w1[2]
        targets[i] = s + np.array([r * dir_xy[0], r * dir_xy[1], z - s[2]])
    return targets


def _ik_path_keypoints(
    fkik: _ArmFKIK,
    q_left: np.ndarray,
    q_r0: np.ndarray,
    q_r1: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, float]:
    """IK each Cartesian target once; pin endpoints to keyframes.

    Wrist DOFs track linear blend q0→q1 (frozen relative to prior); only
    shoulder+elbow solve for wrist XYZ so the path stays continuous.
    """
    n = int(targets.shape[0])
    q_path = np.zeros((n, 7), dtype=np.float64)
    q_seed = q_r0.copy()
    z_err: list[float] = []
    free_mask = np.array([True, True, True, True, False, False, False])
    for i in range(n):
        t = i / (n - 1)
        prior = (1.0 - t) * q_r0 + t * q_r1
        seed = 0.7 * prior + 0.3 * q_seed
        q_r = fkik.ik_wrist(
            q_left,
            seed,
            targets[i],
            free_mask=free_mask,
            q_prior=prior,
            prior_w=0.08,
        )
        q_seed = q_r
        if i == 0:
            q_r = q_r0
        elif i == n - 1:
            q_r = q_r1
        q_path[i] = q_r
        ww, _ = fkik.wrist_and_shoulder(q_left, q_r)
        z_err.append(abs(float(ww[2] - targets[i, 2])))
    return q_path, float(np.max(z_err)) if z_err else 0.0


def _quintic_s(tau: np.ndarray) -> np.ndarray:
    """Rest-to-rest path parameter s(τ)=10τ³−15τ⁴+6τ⁵, τ∈[0,1]."""
    t = np.asarray(tau, dtype=np.float64)
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def _resample_joint_path(q_path: np.ndarray, n_out: int) -> np.ndarray:
    """Cubic-ish resample via linear in s, with rest-to-rest time law on τ."""
    n_in = int(q_path.shape[0])
    if n_out < 2:
        raise ValueError("n_out must be >= 2")
    if n_in == n_out:
        # Still apply quintic retime on the same samples for smooth ends.
        pass
    t_in = np.linspace(0.0, 1.0, n_in)
    tau = np.linspace(0.0, 1.0, n_out)
    s = _quintic_s(tau)
    out = np.zeros((n_out, q_path.shape[1]), dtype=np.float64)
    for j in range(q_path.shape[1]):
        out[:, j] = np.interp(s, t_in, q_path[:, j])
    out[0] = q_path[0]
    out[-1] = q_path[-1]
    return out


def interpolate_right_arm_horizontal_arc(
    q14_start: np.ndarray,
    q14_end: np.ndarray,
    *,
    control_frequency: float = CONTROL_FREQUENCY,
    duration_s: float | None = None,
    max_joint_vel: float = MAX_JOINT_VEL,
    max_joint_acc: float = MAX_JOINT_ACC,
    min_move_time: float = MIN_MOVE_TIME,
    z_mode: str = "hold_start",
    n_ik: int = 17,
    label: str = "horizontal-arc",
    verbose: bool = True,
    tol: float = 1e-6,
    max_iters: int = 25,
) -> tuple[np.ndarray, dict]:
    """Dense 50 Hz right-arm motion along a near-horizontal wrist arc.

    Left arm is held from ``q14_start``. Right arm follows an IK'd horizontal
    wrist arc (keypoints once), then time-resampled until vel/acc OK.
    """
    q0 = np.asarray(q14_start, dtype=np.float64).reshape(14)
    q1 = np.asarray(q14_end, dtype=np.float64).reshape(14)
    q_left = q0[:7].copy()
    q_r0 = q0[7:14].copy()
    q_r1 = q1[7:14].copy()

    if duration_s is None:
        q0_r = np.concatenate([q_left, q_r0])
        q1_r = np.concatenate([q_left, q_r1])
        duration_s = compute_segment_duration(
            q0_r,
            q1_r,
            max_joint_vel=max_joint_vel,
            max_joint_acc=max_joint_acc,
            min_move_time=min_move_time,
            control_frequency=control_frequency,
            joint_names=LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES,
            label=f"{label}  (init duration guess)",
            verbose=verbose,
        )

    fkik = _get_fkik()
    w0, s0 = fkik.wrist_and_shoulder(q_left, q_r0)
    w1, _s1 = fkik.wrist_and_shoulder(q_left, q_r1)

    if verbose:
        print(
            f"{label}: wrist0={w0}, wrist1={w1}, "
            f"Δz={w1[2] - w0[2]:+.4f}m, z_mode={z_mode}, n_ik={n_ik}"
        )

    targets = horizontal_arc_wrist_targets(w0, w1, s0, n_ik, z_mode=z_mode)
    q_path, max_z_err = _ik_path_keypoints(fkik, q_left, q_r0, q_r1, targets)
    if verbose:
        print(f"{label}: IK keypoints done  max_|z_err|={max_z_err:.5f}m")

    dt = 1.0 / control_frequency
    T = float(duration_s)
    traj = np.zeros((0, 14), dtype=np.float64)
    peak_v = 0.0
    peak_a = 0.0
    ok = False

    for it in range(max_iters):
        T = snap_duration_to_control(T, control_frequency)
        n = num_intervals(T, control_frequency)
        q_dense = _resample_joint_path(q_path, n + 1)

        rows = np.zeros((n + 1, 14), dtype=np.float64)
        rows[:, :7] = q_left[None, :]
        rows[:, 7:14] = q_dense

        vel = np.diff(rows, axis=0) / dt
        acc = np.diff(vel, axis=0) / dt if vel.shape[0] >= 2 else np.zeros((0, 14))
        peak_v = float(np.max(np.abs(vel))) if vel.size else 0.0
        peak_a = float(np.max(np.abs(acc))) if acc.size else 0.0

        if verbose:
            print(
                f"{label}  iter={it}  T={T:.6f}s  frames={n + 1}  "
                f"peak_v={peak_v:.6f}  peak_a={peak_a:.6f}"
            )

        if peak_v <= max_joint_vel + tol and peak_a <= max_joint_acc + tol:
            traj = rows
            ok = True
            break

        fv = peak_v / max_joint_vel if peak_v > max_joint_vel else 1.0
        fa = math.sqrt(peak_a / max_joint_acc) if peak_a > max_joint_acc else 1.0
        factor = max(fv, fa, 1.05)
        T *= factor
        if verbose:
            print(f"{label}  over limit → stretch duration by {factor:.4f}")

    if not ok:
        raise RuntimeError(
            f"{label}: failed vel/acc limits after {max_iters} stretches "
            f"(peak_v={peak_v}, peak_a={peak_a})"
        )

    # Quick FK check on dense path endpoints + mid for z flatness.
    mid = traj[len(traj) // 2, 7:14]
    w_mid, _ = fkik.wrist_and_shoulder(q_left, mid)
    z_mid_err = abs(float(w_mid[2] - w0[2])) if z_mode == "hold_start" else 0.0

    info = {
        "duration": float(T),
        "intervals": num_intervals(T, control_frequency),
        "samples": int(traj.shape[0]),
        "peak_velocity": float(peak_v),
        "peak_acceleration": float(peak_a),
        "z_mode": z_mode,
        "max_ik_z_err": float(max_z_err),
        "mid_z_vs_start": float(w_mid[2] - w0[2]),
        "mid_z_err_abs": float(z_mid_err),
        "ok": True,
    }
    if verbose:
        print(
            f"{label}  OK  T={T:.6f}s  rows={traj.shape[0]}  "
            f"mid_Δz={w_mid[2] - w0[2]:+.4f}m"
        )
    return traj, info
