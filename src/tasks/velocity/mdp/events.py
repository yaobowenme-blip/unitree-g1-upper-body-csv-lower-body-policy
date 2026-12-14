from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def hold_joint_pos_targets_to_default(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None=None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
)->None:
    """把 joint_pos_target 写成 default_joint_pos（来自 init_state / HOME_KEYFRAME_LOCO）。"""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    if default_joint_pos is None:
        raise ValueError("default_joint_pos is None")
    asset.set_joint_position_target(
        default_joint_pos[env_ids],
        env_ids=env_ids,
    )