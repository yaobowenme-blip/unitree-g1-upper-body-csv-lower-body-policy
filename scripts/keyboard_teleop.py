from __future__ import annotations
from collections.abc import Callable

import torch
from mjlab.viewer.native.keys import KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_Z, KEY_W, KEY_A, KEY_D, KEY_S

import mujoco

class KeyboardTeleop:
    def __init__(
        self, 
        env,
        get_env_idx: Callable[[], int] | None = None,
        get_viewer = None,

    ):
        self.env = env
        self.get_env_idx = get_env_idx or (lambda:0)
        self.get_viewer = get_viewer or (lambda: None)
        twist = env.unwrapped.command_manager.get_term("twist")
        self.twist = twist
        self.cmd = torch.zeros(3, device=env.unwrapped.device)

        ranges = twist.cfg.ranges
        self.vx_fwd =float(ranges.lin_vel_x[1])
        self.vx_back = float(abs(ranges.lin_vel_x[0]))
        self.wz = float(ranges.ang_vel_z[1])

        self._orig_compute = twist.compute

        def compute(dt:float)-> None:
            # self._orig_compute(dt)
            idx = self.get_env_idx()
            twist.is_standing_env[idx] = False
            twist.is_heading_env[idx] = False
            twist.time_left[idx] = 1e6
            twist.vel_command_b[idx] = self.cmd
            # print(self.cmd.cpu().numpy(), twist.vel_command_b[idx].cpu().numpy())
        
        twist.compute = compute

        print(
            "[INFO] Keyboard teleop:\n"
            "  ↑/↓ : forward/backward\n"
            "  ←/→ : turn left/right\n"
            "  Z   : zero (stand)"
        )
    def on_key(self, key:int)->None:
        if key == KEY_UP:
            self.cmd[0] = self.vx_fwd
        elif key == KEY_DOWN:
            self.cmd[0] = -self.vx_back
        elif key == KEY_LEFT:
            self.cmd[2] = self.wz
        elif key == KEY_RIGHT:
            self.cmd[2] = -self.wz
        elif key == KEY_Z:
            self.cmd.zero_()
        self.restore_tracking_camera()

    def restore_tracking_camera(self)->None:
        viewer = self.get_viewer()
        if viewer is None or viewer.viewer is None:
            return
        cam = viewer.viewer.cam
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING.value
