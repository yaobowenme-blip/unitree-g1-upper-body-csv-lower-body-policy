#!/usr/bin/env python3
"""Preview a traffic gesture CSV on G1 in MuJoCo (no RL / no deploy).

Supports 14-col (arms only) and 17-col (waist+arms) CSVs, matching
ArmMotionPlayer / arm_motion_events extract rules.

Example:
  python scripts/traffic_gesture/visualize_gesture.py \\
      --csv outputs/gesture2_forward_YYYYMMDD.csv --loop --speed 1.0 --plot-arms
  python scripts/traffic_gesture/visualize_gesture.py \\
      --csv outputs/gesture2_forward_YYYYMMDD.csv --mp4 --no-viewer --plot-right
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------------------------------------------------------
# Joint naming / loco defaults (same source as create_gesture1)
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

WAIST_JOINT_NAMES: tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)

# Full 29DoF loco default (deploy.yaml / HOME_KEYFRAME_LOCO expanded)
DEFAULT_JOINT_POS_29: dict[str, float] = {
    "left_hip_pitch_joint": -0.1,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.1,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.3,
    "right_ankle_pitch_joint": -0.2,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.18,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.4,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.4,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

# Hard limits from g1.xml for arm joints (validation)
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


def extract_arm_q(row: np.ndarray, arm_dof: int = 14) -> np.ndarray:
    """Mirror ArmMotionPlayer::extract_arm_q / arm_motion_events._extract_arm_q."""
    n = int(row.shape[0])
    if n == arm_dof:
        return row.astype(np.float64)
    if n == 3 + arm_dof:
        return row[3:].astype(np.float64)
    if n >= 7 + 29:
        ids = np.arange(15, 15 + arm_dof)
        return row[7 + ids].astype(np.float64)
    if n >= 29 and n > max(range(15, 15 + arm_dof)):
        ids = np.arange(15, 15 + arm_dof)
        return row[ids].astype(np.float64)
    raise ValueError(
        f"unsupported csv cols={n}, expected 14 (arms), 17 (waist+arms), "
        f"or >=36 (root7+29). arm_dof={arm_dof}"
    )


def load_gesture_csv(path: Path) -> tuple[np.ndarray, int]:
    """Load CSV → (T, 14) arm trajectory and original column count."""
    rows = np.loadtxt(path, delimiter=",")
    if rows.ndim == 1:
        rows = rows[None, :]
    ncols = int(rows.shape[1])
    frames = np.stack([extract_arm_q(r) for r in rows], axis=0)
    return frames, ncols


def check_csv(
    arm_q: np.ndarray,
    ncols: int,
    control_frequency: float,
) -> None:
    """Print summary and raise on format / NaN / limit errors."""
    t_rows, arm_dof = arm_q.shape
    if arm_dof != 14:
        raise ValueError(f"arm extract produced dof={arm_dof}, expected 14")
    if ncols not in (14, 17) and ncols < 36 and ncols < 29:
        # extract_arm_q already validates; keep explicit for traffic loader
        pass
    if ncols not in (14, 17, 29) and ncols < 36:
        # Allow 29 full-joint rows via extract path
        if ncols != 29:
            raise ValueError(
                f"CSV cols={ncols} not compatible with traffic motion loader "
                f"(expect 14 arms, 17 waist+arms, 29 joints, or >=36 root+joints)"
            )

    duration = (t_rows - 1) / control_frequency if t_rows > 1 else 0.0
    print("=== CSV check ===")
    print(f"CSV shape (raw cols):  ({t_rows}, {ncols})")
    print(f"arm frames shape:      {arm_q.shape}")
    print(f"total frames:          {t_rows}")
    print(f"control_frequency:     {control_frequency} Hz")
    print(f"total duration:        {duration:.4f} s")
    print("joint names (columns after extract):")
    for i, name in enumerate(ARM_JOINT_NAMES):
        print(f"  [{i:2d}] {name}")
    print(f"first frame: {np.array2string(arm_q[0], precision=4, separator=', ')}")
    print(f"last frame:  {np.array2string(arm_q[-1], precision=4, separator=', ')}")

    if not np.isfinite(arm_q).all():
        raise ValueError("CSV contains NaN or Inf")

    for t in range(t_rows):
        for name, val in zip(ARM_JOINT_NAMES, arm_q[t], strict=True):
            lo, hi = ARM_JOINT_LIMITS[name]
            if val < lo or val > hi:
                raise ValueError(
                    f"joint limit violated at frame {t}: {name}={val} not in [{lo}, {hi}]"
                )

    print("checks passed: finite values, joint limits, column mapping OK")


def report_kinematics(arm_q: np.ndarray, control_frequency: float) -> None:
    """Print max |dq/dt|, |d2q/dt2|, |Δq| with frame / time / joint."""
    dt = 1.0 / control_frequency
    if arm_q.shape[0] < 2:
        print("kinematics: need >= 2 frames")
        return

    dq = np.diff(arm_q, axis=0)
    vel = dq / dt
    abs_vel = np.abs(vel)
    i_v = np.unravel_index(int(np.argmax(abs_vel)), abs_vel.shape)
    f_v, j_v = int(i_v[0]), int(i_v[1])
    print(
        f"max |dq/dt| = {abs_vel[f_v, j_v]:.6f} rad/s "
        f"at frame {f_v}->{f_v + 1}, t={f_v * dt:.4f}s, "
        f"joint={ARM_JOINT_NAMES[j_v]}"
    )

    abs_dq = np.abs(dq)
    i_d = np.unravel_index(int(np.argmax(abs_dq)), abs_dq.shape)
    f_d, j_d = int(i_d[0]), int(i_d[1])
    print(
        f"max |Δq| per step = {abs_dq[f_d, j_d]:.6f} rad "
        f"at frame {f_d}->{f_d + 1}, t={f_d * dt:.4f}s, "
        f"joint={ARM_JOINT_NAMES[j_d]}"
    )

    if arm_q.shape[0] < 3:
        print("max |d²q/dt²|: n/a (need >= 3 frames)")
        return
    acc = np.diff(vel, axis=0) / dt
    abs_acc = np.abs(acc)
    i_a = np.unravel_index(int(np.argmax(abs_acc)), abs_acc.shape)
    f_a, j_a = int(i_a[0]), int(i_a[1])
    print(
        f"max |d²q/dt²| = {abs_acc[f_a, j_a]:.6f} rad/s² "
        f"at frame {f_a + 1}, t={(f_a + 1) * dt:.4f}s, "
        f"joint={ARM_JOINT_NAMES[j_a]}"
    )


def plot_arm_curves(
    arm_q: np.ndarray,
    control_frequency: float,
    csv_path: Path,
    *,
    plot_left: bool = True,
    plot_right: bool = False,
) -> None:
    """Plot selected arm joint curves vs time (t = frame / control_frequency)."""
    import matplotlib.pyplot as plt

    if not plot_left and not plot_right:
        return

    t = np.arange(arm_q.shape[0], dtype=np.float64) / control_frequency
    n_axes = int(plot_left) + int(plot_right)
    fig, axes = plt.subplots(n_axes, 1, figsize=(10, 4.5 * n_axes), sharex=True)
    if n_axes == 1:
        axes = [axes]

    ax_i = 0
    if plot_left:
        ax = axes[ax_i]
        left = arm_q[:, :7]
        for i, name in enumerate(LEFT_ARM_JOINT_NAMES):
            ax.plot(t, left[:, i], label=name.replace("_joint", ""))
        ax.set_ylabel("joint position (rad)")
        ax.set_title(f"left arm — {csv_path.name}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        ax_i += 1

    if plot_right:
        ax = axes[ax_i]
        right = arm_q[:, 7:14]
        for i, name in enumerate(RIGHT_ARM_JOINT_NAMES):
            ax.plot(t, right[:, i], label=name.replace("_joint", ""))
        ax.set_ylabel("joint position (rad)")
        ax.set_title(f"right arm — {csv_path.name}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    plt.show()


def plot_left_arm(arm_q: np.ndarray, control_frequency: float, csv_path: Path) -> None:
    """Backward-compatible alias: left arm only."""
    plot_arm_curves(
        arm_q, control_frequency, csv_path, plot_left=True, plot_right=False
    )


def build_joint_qpos_map(model) -> dict[str, int]:
    """joint name → qpos address."""
    import mujoco

    mapping: dict[str, int] = {}
    for j_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id)
        if name is None:
            continue
        mapping[name] = int(model.jnt_qposadr[j_id])
    return mapping


def load_g1_model():
    """Load G1 scene used by simulate/deploy (floor + lights + robot).

    Prefer ``scene_g1.xml`` over bare ``g1.xml``: the robot-only MJCF has no
    ground plane and puts visual meshes in geom group 2, which looks like a
    black empty viewer.
    """
    import mujoco

    scene_xml = (
        _REPO_ROOT
        / "src"
        / "assets"
        / "robots"
        / "unitree_g1"
        / "xmls"
        / "scene_g1.xml"
    )
    if not scene_xml.is_file():
        raise FileNotFoundError(scene_xml)

    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    # Brighter backdrop than the default black skybox in scene_g1.xml
    model.vis.headlight.ambient[:] = (0.4, 0.4, 0.4)
    model.vis.headlight.diffuse[:] = (0.8, 0.8, 0.8)
    model.vis.rgba.haze[:] = (0.15, 0.25, 0.35, 1.0)
    data = mujoco.MjData(model)
    return model, data


def apply_default_standing(data, qpos_map: dict[str, int]) -> None:
    """Legs + waist + idle arms at loco default; free joint upright."""
    # Free joint root: keep compiled keyframe / zeros; set height if freejoint
    if "floating_base_joint" in qpos_map or data.qpos.shape[0] >= 7:
        # Standard G1 freejoint is first 7 qpos: pos(3)+quat(4)
        data.qpos[0:3] = np.array([0.0, 0.0, 0.8])
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz

    for name, val in DEFAULT_JOINT_POS_29.items():
        if name not in qpos_map:
            raise KeyError(f"joint {name} not found in model qpos map")
        data.qpos[qpos_map[name]] = val


def apply_arm_frame(
    data,
    qpos_map: dict[str, int],
    arm_q: np.ndarray,
) -> None:
    for name, val in zip(ARM_JOINT_NAMES, arm_q, strict=True):
        data.qpos[qpos_map[name]] = float(val)


def _make_scene_option():
    import mujoco

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1  # floor
    opt.geomgroup[1] = 1  # robot visual meshes
    return opt


def _make_preview_camera(
    data,
    *,
    azimuth: float = -140.0,
    elevation: float = -20.0,
    distance: float = 2.5,
):
    import mujoco

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = data.qpos[0:3]
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


# Named views for MP4 / viewer. Robot faces +X; right is -Y.
# MuJoCo free-cam: pos ≈ lookat + dist * (cos(e)*cos(az), cos(e)*sin(az), sin(e)).
CAMERA_VIEWS: dict[str, dict[str, float]] = {
    "default": {"azimuth": -140.0, "elevation": -20.0, "distance": 2.5},
    # 正面：正对机器人前方（front_right=140 再偏前）
    "front": {"azimuth": 180.0, "elevation": -18.0, "distance": 2.6},
    # 右前：相机在机器人右前方
    "front_right": {"azimuth": 140.0, "elevation": -18.0, "distance": 2.6},
}


def render_mp4(
    arm_q: np.ndarray,
    control_frequency: float,
    out_path: Path,
    *,
    speed: float = 1.0,
    width: int = 640,
    height: int = 480,
    azimuth: float = -140.0,
    elevation: float = -20.0,
    distance: float = 2.5,
) -> Path:
    """Offscreen-render the gesture and write an MP4 (imageio / ffmpeg)."""
    import os

    # Must select a headless GL backend before mujoco creates a context.
    # Prefer EGL; fall back to OSMesa if EGL is unavailable.
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    try:
        if os.environ.get("MUJOCO_GL") == "egl":
            import mujoco.egl  # noqa: F401
        elif os.environ.get("MUJOCO_GL") == "osmesa":
            import mujoco.osmesa  # noqa: F401
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        import mujoco.osmesa  # noqa: F401

    import imageio.v2 as imageio
    import mujoco

    if speed <= 0:
        raise ValueError("--speed must be > 0")

    model, data = load_g1_model()
    # MuJoCo offscreen framebuffer defaults are often 640x480; bump to fit request.
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))

    qpos_map = build_joint_qpos_map(model)
    for name in ARM_JOINT_NAMES:
        if name not in qpos_map:
            raise KeyError(f"missing arm joint in model: {name}")

    apply_default_standing(data, qpos_map)
    apply_arm_frame(data, qpos_map, arm_q[0])
    mujoco.mj_forward(model, data)

    scene_option = _make_scene_option()
    camera = _make_preview_camera(
        data, azimuth=azimuth, elevation=elevation, distance=distance
    )
    renderer = mujoco.Renderer(model, height=height, width=width)

    # Keep all CSV frames; speed scales playback rate in the video file.
    fps = max(control_frequency * speed, 1e-3)
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = arm_q.shape[0]
    print(
        f"rendering mp4: frames={n}, fps={fps:.3f} "
        f"(control_frequency={control_frequency} * speed={speed}), "
        f"size={width}x{height}, "
        f"cam(az={azimuth:.1f}, el={elevation:.1f}, dist={distance:.2f}), "
        f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} "
        f"-> {out_path}"
    )

    try:
        writer_kw = {"fps": fps, "codec": "libx264", "quality": 8}
        with imageio.get_writer(str(out_path), **writer_kw) as writer:
            for i in range(n):
                apply_default_standing(data, qpos_map)
                apply_arm_frame(data, qpos_map, arm_q[i])
                mujoco.mj_forward(model, data)
                camera.lookat[:] = data.qpos[0:3]
                renderer.update_scene(data, camera=camera, scene_option=scene_option)
                writer.append_data(renderer.render())
    except TypeError:
        # Older imageio may not accept codec/quality.
        with imageio.get_writer(str(out_path), fps=fps) as writer:
            for i in range(n):
                apply_default_standing(data, qpos_map)
                apply_arm_frame(data, qpos_map, arm_q[i])
                mujoco.mj_forward(model, data)
                camera.lookat[:] = data.qpos[0:3]
                renderer.update_scene(data, camera=camera, scene_option=scene_option)
                writer.append_data(renderer.render())

    renderer.close()
    print(f"saved mp4: {out_path}")
    return out_path


def play_viewer(
    arm_q: np.ndarray,
    control_frequency: float,
    *,
    loop: bool,
    speed: float,
) -> None:
    import mujoco
    import mujoco.viewer

    if speed <= 0:
        raise ValueError("--speed must be > 0")

    model, data = load_g1_model()
    qpos_map = build_joint_qpos_map(model)
    for name in ARM_JOINT_NAMES:
        if name not in qpos_map:
            raise KeyError(f"missing arm joint in model: {name}")

    apply_default_standing(data, qpos_map)
    apply_arm_frame(data, qpos_map, arm_q[0])
    mujoco.mj_forward(model, data)

    dt = 1.0 / control_frequency
    frame_hold = dt / speed
    n = arm_q.shape[0]
    idx = 0

    print(
        f"viewer play: frames={n}, freq={control_frequency} Hz, "
        f"speed={speed}x, loop={loop}, frame_hold={frame_hold:.4f}s"
    )

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # scene_g1 visual meshes are group 1; ensure they are shown.
        viewer.opt.geomgroup[:] = 0
        viewer.opt.geomgroup[0] = 1  # floor / default
        viewer.opt.geomgroup[1] = 1  # robot visual meshes
        # Prefer the tracking camera if present.
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "track")
        if cam_id < 0:
            cam_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_CAMERA, "tracking"
            )
        if cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id
        else:
            viewer.cam.lookat[:] = data.qpos[0:3]
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = -140
            viewer.cam.elevation = -20

        while viewer.is_running():
            t0 = time.time()
            apply_default_standing(data, qpos_map)
            apply_arm_frame(data, qpos_map, arm_q[idx])
            mujoco.mj_forward(model, data)
            viewer.sync()

            idx += 1
            if idx >= n:
                if loop:
                    idx = 0
                else:
                    # Hold last frame until window closed
                    idx = n - 1

            elapsed = time.time() - t0
            sleep_t = frame_hold - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize traffic gesture CSV on G1.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to gesture CSV")
    parser.add_argument(
        "--control-frequency",
        type=float,
        default=50.0,
        help="Playback / timebase Hz (must match CSV generation; default 50)",
    )
    parser.add_argument("--loop", action="store_true", help="Loop playback")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--plot", action="store_true", help="Plot left-arm joint curves")
    parser.add_argument(
        "--plot-right",
        action="store_true",
        help="Plot right-arm joint curves",
    )
    parser.add_argument(
        "--plot-arms",
        action="store_true",
        help="Plot both left and right arm joint curves",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Skip MuJoCo viewer (check/plot/mp4 only)",
    )
    parser.add_argument(
        "--mp4",
        nargs="?",
        const="AUTO",
        default=None,
        help=(
            "Save offscreen render to MP4. "
            "Optional path; default outputs/<csv_stem>.mp4"
        ),
    )
    parser.add_argument("--width", type=int, default=640, help="MP4 width")
    parser.add_argument("--height", type=int, default=480, help="MP4 height")
    parser.add_argument(
        "--view",
        type=str,
        default="default",
        choices=sorted(CAMERA_VIEWS.keys()),
        help="Named camera view (default | front | front_right)",
    )
    parser.add_argument("--azimuth", type=float, default=None, help="Override camera azimuth (deg)")
    parser.add_argument(
        "--elevation", type=float, default=None, help="Override camera elevation (deg)"
    )
    parser.add_argument(
        "--distance", type=float, default=None, help="Override camera distance (m)"
    )
    args = parser.parse_args()

    # Select GL backend early for headless MP4 (before any mujoco import).
    if args.mp4 is not None:
        import os

        os.environ.setdefault("MUJOCO_GL", "egl")

    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    arm_q, ncols = load_gesture_csv(csv_path)
    check_csv(arm_q, ncols, args.control_frequency)
    report_kinematics(arm_q, args.control_frequency)

    view = CAMERA_VIEWS[args.view]
    cam_azimuth = float(args.azimuth if args.azimuth is not None else view["azimuth"])
    cam_elevation = float(
        args.elevation if args.elevation is not None else view["elevation"]
    )
    cam_distance = float(args.distance if args.distance is not None else view["distance"])

    if args.plot or args.plot_right or args.plot_arms:
        plot_arm_curves(
            arm_q,
            args.control_frequency,
            csv_path,
            plot_left=bool(args.plot or args.plot_arms),
            plot_right=bool(args.plot_right or args.plot_arms),
        )

    if args.mp4 is not None:
        if args.mp4 == "AUTO":
            suffix = "" if args.view == "default" else f"_{args.view}"
            out_mp4 = csv_path.with_name(f"{csv_path.stem}{suffix}.mp4")
        else:
            out_mp4 = Path(args.mp4)
        render_mp4(
            arm_q,
            args.control_frequency,
            out_mp4,
            speed=args.speed,
            width=args.width,
            height=args.height,
            azimuth=cam_azimuth,
            elevation=cam_elevation,
            distance=cam_distance,
        )

    if not args.no_viewer:
        play_viewer(
            arm_q,
            args.control_frequency,
            loop=args.loop,
            speed=args.speed,
        )


if __name__ == "__main__":
    main()