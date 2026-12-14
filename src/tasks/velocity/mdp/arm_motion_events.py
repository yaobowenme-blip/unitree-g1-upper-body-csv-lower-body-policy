from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING, Sequence
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

G1_ARM_JOINT_NAMES: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

def _extract_arm_q(row: np.ndarray, arm_dof: int) -> np.ndarray:
    """对齐 C++ ArmMotionPlayer::extract_arm_q。"""
    n = int(row.shape[0])
    if n == arm_dof:
        return row.astype(np.float32)
    if n == 3 + arm_dof:  # 腰3 + 臂14（你的 gesture csv）
        return row[3:].astype(np.float32)
    if n >= 7 + 29:  # root7 + 全身29
        # 默认按 motor 15..28
        ids = list(range(15, 15 + arm_dof))
        return row[7 + np.array(ids)].astype(np.float32)
    raise ValueError(f"unsupported csv cols={n}, arm_dof={arm_dof}")

def _load_clip(path: str | Path, arm_dof: int) -> torch.Tensor:
    """返回 (T, arm_dof) float32 CPU tensor。"""
    path = Path(path)
    rows = np.loadtxt(path, delimiter=",")
    if rows.ndim == 1:
        rows = rows[None, :]
    frames = [_extract_arm_q(r, arm_dof) for r in rows]
    return torch.tensor(np.stack(frames, axis=0), dtype=torch.float32)

class play_arm_motion_from_csv:
    """每步把 CSV 手臂目标写入 joint_pos_target（不改 policy action）。
    用法：EventTermCfg(func=play_arm_motion_from_csv, mode=\"step\", params=...)
    """
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        params = cfg.params
        self._env = env
        self._device = env.device
        self._num_envs = env.num_envs
        self._step_dt = env.step_dt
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
        self._motion_dt: float = float(params.get("motion_dt", 1.0 / 15.0))
        self._play_prob: float = float(params.get("play_prob", 0.5))
        self._random_start: bool = bool(params.get("random_start", True))
        clips: list[torch.Tensor] = []
        durations: list[float] = []
        for p in motion_files:
            clip = _load_clip(p, self._arm_dof).to(self._device)  # (T, 14)
            clips.append(clip)
            durations.append(max((clip.shape[0] - 1) * self._motion_dt, self._motion_dt))
        if not clips:
            raise ValueError("motion_files is empty")
        self._clips = clips
        self._durations = torch.tensor(durations, device=self._device, dtype=torch.float32)
        self._num_clips = len(clips)
        # 默认臂姿（来自 HOME_KEYFRAME_LOCO / default_joint_pos）
        default_q = self._asset.data.default_joint_pos
        assert default_q is not None
        self._default_arm_q = default_q[0, self._arm_joint_ids].clone()  # (14,)
        # per-env 状态
        self._active = torch.zeros(self._num_envs, device=self._device, dtype=torch.bool)
        self._clip_id = torch.zeros(self._num_envs, device=self._device, dtype=torch.long)
        self._time_s = torch.zeros(self._num_envs, device=self._device, dtype=torch.float32)
        # 启动时给全部 env 采一次
        self.reset(env_ids=None)
    
    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self._num_envs, device=self._device)[env_ids]
        n = len(env_ids)
        if n == 0:
            return
        self._active[env_ids] = torch.rand(n, device=self._device) < self._play_prob
        self._clip_id[env_ids] = torch.randint(
            0, self._num_clips, (n,), device=self._device
        )
        if self._random_start:
            # 在各自 clip 时长内均匀随机相位
            dur = self._durations[self._clip_id[env_ids]]
            self._time_s[env_ids] = torch.rand(n, device=self._device) * dur
        else:
            self._time_s[env_ids] = 0.0
        # reset 当下立刻写一次 target（否则要等下一个 step）
        self._apply_targets(env_ids)
    
    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        motion_files: Sequence[str],
        motion_dt: float,
        play_prob: float,
        asset_cfg: SceneEntityCfg,
        random_start: bool = True,
    ) -> None:
        # step 模式：env_ids 恒为 None，对所有 env 推进
        del env, env_ids, motion_files, motion_dt, play_prob, asset_cfg, random_start
        all_ids = torch.arange(self._num_envs, device=self._device)
        # 推进播放时间；播完后停在最后一帧（对齐 deploy Idle hold）
        playing = self._active
        self._time_s[playing] += self._step_dt
        dur = self._durations[self._clip_id]
        done = playing & (self._time_s >= dur)
        if done.any():
            self._time_s[done] = dur[done]
            # 保持 active=True，_sample_arm_q 会取最后一帧
        self._apply_targets(all_ids)
    
    def _sample_arm_q(self, env_ids: torch.Tensor) -> torch.Tensor:
        """(N, 14)"""
        n = len(env_ids)
        out = self._default_arm_q.expand(n, -1).clone()
        active = self._active[env_ids]
        if not active.any():
            return out
        a_ids = env_ids[active]
        # 按 clip 分组插值，避免不同长度 clip 无法 batch
        for c in range(self._num_clips):
            mask = self._clip_id[a_ids] == c
            if not mask.any():
                continue
            ids = a_ids[mask]
            clip = self._clips[c]  # (T, 14)
            t = self._time_s[ids] / self._motion_dt
            t0 = torch.floor(t).long().clamp(0, clip.shape[0] - 1)
            t1 = (t0 + 1).clamp(0, clip.shape[0] - 1)
            alpha = (t - t0.float()).unsqueeze(-1)
            q = (1.0 - alpha) * clip[t0] + alpha * clip[t1]
            # 写回 out 中对应 active 子块
            out_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)[mask]
            out[out_idx] = q
        return out
    
    def _apply_targets(self, env_ids: torch.Tensor) -> None:
        q = self._sample_arm_q(env_ids)
        self._asset.data.joint_pos_target[
            env_ids[:, None], self._arm_joint_ids
        ] = q
        