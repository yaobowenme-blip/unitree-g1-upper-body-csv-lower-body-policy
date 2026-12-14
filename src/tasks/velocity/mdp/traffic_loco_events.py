from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

from src.tasks.velocity.mdp.arm_motion_events import (
    G1_ARM_JOINT_NAMES,
    _load_clip,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

MODE_LOCOMOTION = 0
MODE_STAND_DEFAULT = 1
MODE_TRAFFIC_GESTURE = 2

MODE_NAMES = {
    MODE_LOCOMOTION: "locomotion",
    MODE_STAND_DEFAULT: "stand_default",
    MODE_TRAFFIC_GESTURE: "traffic_gesture",
}

_MIN_CMD_NORM = 0.1


def _get_traffic_loco_controller(env: ManagerBasedRlEnv) -> TrafficLocoController:
    ctrl = getattr(env, "_traffic_loco_controller", None)
    if ctrl is None:
        raise RuntimeError("TrafficLocoController is not initialized on this env")
    return ctrl


def traffic_loco_mode_locomotion(env: ManagerBasedRlEnv) -> torch.Tensor:
    ctrl = _get_traffic_loco_controller(env)
    return (ctrl.mode == MODE_LOCOMOTION).float()


def traffic_loco_mode_stand_default(env: ManagerBasedRlEnv) -> torch.Tensor:
    ctrl = _get_traffic_loco_controller(env)
    return (ctrl.mode == MODE_STAND_DEFAULT).float()


def traffic_loco_mode_traffic_gesture(env: ManagerBasedRlEnv) -> torch.Tensor:
    ctrl = _get_traffic_loco_controller(env)
    return (ctrl.mode == MODE_TRAFFIC_GESTURE).float()


class TrafficLocoController:
    """g1_loco_traffic: three mutually exclusive modes at reset."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        params = cfg.params
        self._env = env
        env._traffic_loco_controller = self
        self._device = env.device
        self._num_envs = env.num_envs
        self._step_dt = env.step_dt
        self._step_count = 0

        self._traffic_enabled: bool = bool(params.get("traffic_enabled", True))
        self._locomotion_prob: float = float(params.get("locomotion_prob", 0.4))
        self._stand_default_prob: float = float(params.get("stand_default_prob", 0.1))
        self._traffic_gesture_prob: float = float(
            params.get("traffic_gesture_prob", 0.5)
        )
        mode_probs = torch.tensor(
            [
                self._locomotion_prob,
                self._stand_default_prob,
                self._traffic_gesture_prob,
            ],
            device=self._device,
            dtype=torch.float32,
        )
        prob_sum = mode_probs.sum().item()
        if abs(prob_sum - 1.0) > 1e-5:
            raise ValueError(
                "locomotion_prob + stand_default_prob + traffic_gesture_prob "
                f"must sum to 1.0, got {prob_sum}"
            )
        self._mode_probs = mode_probs

        self._motion_dt: float = float(params.get("motion_dt", 1.0 / 15.0))
        self._default_hold_s: float = float(
            params.get("default_hold_s", self._motion_dt)
        )
        self._command_name: str = str(params.get("command_name", "twist"))
        self._log_interval_steps: int = int(params.get("log_interval_steps", 100))
        self._random_motion_id: bool = bool(params.get("random_motion_id", True))
        log_dir_raw = params.get("motion_id_log_dir", None)
        # Only rank 0 writes; avoid multi-GPU races on the same txt files.
        rank = int(os.environ.get("RANK", "0"))
        self._motion_id_log_dir: Path | None = (
            Path(log_dir_raw) if log_dir_raw and rank == 0 else None
        )

        asset_cfg: SceneEntityCfg = params.get("asset_cfg", SceneEntityCfg("robot"))
        self._asset: Entity = env.scene[asset_cfg.name]
        joint_ids, _ = self._asset.find_joints(
            list(G1_ARM_JOINT_NAMES),
            preserve_order=True,
        )
        self._arm_joint_ids = torch.tensor(joint_ids, device=self._device, dtype=torch.long)
        self._arm_dof = len(joint_ids)
        assert self._arm_dof == 14, f"expected 14 arm joints, got {self._arm_dof}"

        motion_files: Sequence[str] = params["motion_files"]
        clips: list[torch.Tensor] = []
        durations: list[float] = []
        self._motion_file_paths: list[str] = [str(p) for p in motion_files]
        for path in motion_files:
            clip = _load_clip(path, self._arm_dof).to(self._device)
            clips.append(clip)
            durations.append(max((clip.shape[0] - 1) * self._motion_dt, self._motion_dt))
        if not clips:
            raise ValueError("motion_files is empty")
        self._clips = clips
        self._durations = torch.tensor(durations, device=self._device, dtype=torch.float32)
        self._num_clips = len(clips)
        self._motion_id_counts = torch.zeros(
            self._num_clips, device=self._device, dtype=torch.long
        )
        self._write_motion_id_map()

        default_q = self._asset.data.default_joint_pos
        assert default_q is not None
        self._default_arm_q = default_q[0, self._arm_joint_ids].clone()

        self._mode = torch.full(
            (self._num_envs,),
            MODE_LOCOMOTION,
            device=self._device,
            dtype=torch.long,
        )
        self._motion_id = torch.zeros(self._num_envs, device=self._device, dtype=torch.long)
        self._motion_frame = torch.zeros(
            self._num_envs,
            device=self._device,
            dtype=torch.long,
        )
        self._motion_active = torch.zeros(
            self._num_envs,
            device=self._device,
            dtype=torch.bool,
        )
        self._time_s = torch.zeros(self._num_envs, device=self._device, dtype=torch.float32)
        self._default_hold_time = torch.zeros(
            self._num_envs,
            device=self._device,
            dtype=torch.float32,
        )

        self.reset(env_ids=None)

    @property
    def mode(self) -> torch.Tensor:
        return self._mode

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self._num_envs, device=self._device)[env_ids]
        if len(env_ids) == 0:
            return

        n = len(env_ids)
        if self._traffic_enabled:
            self._mode[env_ids] = torch.multinomial(
                self._mode_probs.unsqueeze(0).expand(n, -1),
                num_samples=1,
            ).squeeze(-1)
        else:
            self._mode[env_ids] = MODE_LOCOMOTION

        self._motion_id[env_ids] = 0
        self._motion_frame[env_ids] = 0
        self._time_s[env_ids] = 0.0
        self._default_hold_time[env_ids] = 0.0
        self._motion_active[env_ids] = False

        self._apply_arm_targets(env_ids)
        if hasattr(self._env, "command_manager"):
            self._enforce_velocity_by_mode(env_ids)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        **kwargs,
    ) -> None:
        del env, env_ids, kwargs
        self._step_count += 1
        all_ids = torch.arange(self._num_envs, device=self._device)

        traffic_ids = (self._mode == MODE_TRAFFIC_GESTURE).nonzero(as_tuple=False).flatten()
        non_traffic_ids = (self._mode != MODE_TRAFFIC_GESTURE).nonzero(as_tuple=False).flatten()

        if len(traffic_ids) > 0:
            self._advance_traffic_motion(traffic_ids)
        if len(non_traffic_ids) > 0:
            self._motion_active[non_traffic_ids] = False
            self._motion_frame[non_traffic_ids] = 0

        self._apply_arm_targets(all_ids)
        self._enforce_velocity_by_mode(all_ids)
        self._maybe_log()

    def _advance_traffic_motion(self, traffic_ids: torch.Tensor) -> None:
        playing = self._motion_active[traffic_ids]
        holding = ~playing

        if playing.any():
            play_ids = traffic_ids[playing]
            self._time_s[play_ids] += self._step_dt
            clip_ids = self._motion_id[play_ids]
            dur = self._durations[clip_ids]
            self._motion_frame[play_ids] = torch.floor(
                self._time_s[play_ids] / self._motion_dt
            ).long()

            done = self._time_s[play_ids] >= dur
            if done.any():
                done_ids = play_ids[done]
                self._motion_active[done_ids] = False
                self._time_s[done_ids] = 0.0
                self._motion_frame[done_ids] = 0
                self._default_hold_time[done_ids] = 0.0

        if holding.any():
            hold_ids = traffic_ids[holding]
            self._default_hold_time[hold_ids] += self._step_dt
            ready = self._default_hold_time[hold_ids] >= self._default_hold_s
            if ready.any():
                start_ids = hold_ids[ready]
                self._motion_active[start_ids] = True
                self._time_s[start_ids] = 0.0
                self._motion_frame[start_ids] = 0
                self._default_hold_time[start_ids] = 0.0
                self._assign_motion_ids(start_ids)

    def _assign_motion_ids(self, env_ids: torch.Tensor) -> None:
        """Pick CSV clip index when playback starts (uniform over motion_files)."""
        if self._random_motion_id and self._num_clips > 1:
            self._motion_id[env_ids] = torch.randint(
                0,
                self._num_clips,
                (len(env_ids),),
                device=self._device,
            )
        else:
            self._motion_id[env_ids] = 0
        self._record_motion_id_counts(env_ids)

    def _write_motion_id_map(self) -> None:
        """Write motion_id → CSV path once into the training log dir."""
        if self._motion_id_log_dir is None:
            return
        self._motion_id_log_dir.mkdir(parents=True, exist_ok=True)
        map_path = self._motion_id_log_dir / "motion_id_map.txt"
        lines = [
            "# motion_id used in training (TrafficLocoController)",
            f"# random_motion_id={self._random_motion_id}",
            f"# num_clips={self._num_clips}",
        ]
        for i, path in enumerate(self._motion_file_paths):
            lines.append(f"{i}\t{path}")
        map_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts_path = self._motion_id_log_dir / "motion_id_counts.txt"
        header = "step\ttotal\t" + "\t".join(
            f"id{i}" for i in range(self._num_clips)
        )
        counts_path.write_text(header + "\n", encoding="utf-8")
        print(f"[traffic_loco] wrote motion_id map → {map_path}")

    def _record_motion_id_counts(self, env_ids: torch.Tensor) -> None:
        ids = self._motion_id[env_ids]
        for clip_idx in range(self._num_clips):
            self._motion_id_counts[clip_idx] += (ids == clip_idx).sum()

    def _flush_motion_id_counts(self) -> None:
        if self._motion_id_log_dir is None:
            return
        counts = self._motion_id_counts.detach().cpu().tolist()
        total = int(sum(counts))
        line = (
            f"{self._step_count}\t{total}\t"
            + "\t".join(str(int(c)) for c in counts)
            + "\n"
        )
        with (self._motion_id_log_dir / "motion_id_counts.txt").open(
            "a", encoding="utf-8"
        ) as f:
            f.write(line)

    def _sample_arm_q(self, env_ids: torch.Tensor) -> torch.Tensor:
        n = len(env_ids)
        out = self._default_arm_q.expand(n, -1).clone()

        traffic_mask = self._mode[env_ids] == MODE_TRAFFIC_GESTURE
        active = self._motion_active[env_ids] & traffic_mask
        if not active.any():
            return out

        a_ids = env_ids[active]
        for clip_idx in range(self._num_clips):
            mask = self._motion_id[a_ids] == clip_idx
            if not mask.any():
                continue
            ids = a_ids[mask]
            clip = self._clips[clip_idx]
            t = self._time_s[ids] / self._motion_dt
            t0 = torch.floor(t).long().clamp(0, clip.shape[0] - 1)
            t1 = (t0 + 1).clamp(max=clip.shape[0] - 1)
            alpha = (t - t0.float()).unsqueeze(-1)
            q = (1.0 - alpha) * clip[t0] + alpha * clip[t1]
            out_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)[mask]
            out[out_idx] = q
        return out

    def _apply_arm_targets(self, env_ids: torch.Tensor) -> None:
        q = self._sample_arm_q(env_ids)
        self._asset.data.joint_pos_target[
            env_ids[:, None], self._arm_joint_ids
        ] = q

    def _resample_nonzero_velocity(
        self,
        twist: UniformVelocityCommand,
        env_ids: torch.Tensor,
    ) -> None:
        cfg = twist.cfg
        n = len(env_ids)
        r = torch.empty(n, device=self._device)
        twist.vel_command_b[env_ids, 0] = r.uniform_(*cfg.ranges.lin_vel_x)
        twist.vel_command_b[env_ids, 1] = r.uniform_(*cfg.ranges.lin_vel_y)
        twist.vel_command_b[env_ids, 2] = r.uniform_(*cfg.ranges.ang_vel_z)

        small = torch.norm(twist.vel_command_b[env_ids], dim=1) <= _MIN_CMD_NORM
        if small.any():
            fallback = env_ids[small]
            twist.vel_command_b[fallback, 0] = max(_MIN_CMD_NORM, cfg.ranges.lin_vel_x[0])

    def _enforce_velocity_by_mode(self, env_ids: torch.Tensor | None = None) -> None:
        if not hasattr(self._env, "command_manager"):
            return
        twist = self._env.command_manager.get_term(self._command_name)
        assert isinstance(twist, UniformVelocityCommand)
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)

        modes = self._mode[env_ids]

        zero_mask = (modes == MODE_STAND_DEFAULT) | (modes == MODE_TRAFFIC_GESTURE)
        zero_ids = env_ids[zero_mask]
        if len(zero_ids) > 0:
            twist.is_standing_env[zero_ids] = True
            twist.vel_command_b[zero_ids, :] = 0.0

        loco_ids = env_ids[modes == MODE_LOCOMOTION]
        if len(loco_ids) > 0:
            twist.is_standing_env[loco_ids] = False
            small = torch.norm(twist.vel_command_b[loco_ids], dim=1) <= _MIN_CMD_NORM
            if small.any():
                self._resample_nonzero_velocity(twist, loco_ids[small])

    def _maybe_log(self) -> None:
        if self._step_count % self._log_interval_steps != 0:
            return
        self._flush_motion_id_counts()
        if not hasattr(self._env, "command_manager"):
            return
        twist = self._env.command_manager.get_term(self._command_name)
        cmd = twist.command[0].detach().cpu().tolist()
        mode_str = MODE_NAMES[int(self._mode[0].item())]
        print(
            "[traffic_loco] env0 "
            f"mode={mode_str} "
            f"vel_cmd={[round(x, 4) for x in cmd]} "
            f"motion_id={self._motion_id[0].item()} "
            f"motion_frame={self._motion_frame[0].item()} "
            f"motion_active={self._motion_active[0].item()}"
        )
