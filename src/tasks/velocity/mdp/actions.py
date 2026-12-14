"""Custom action terms for velocity tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# Keep in sync with deploy.yaml: actions.JointPositionAction.action_ema_alpha
DEFAULT_ACTION_EMA_ALPHA = 0.4


@dataclass(kw_only=True)
class EmaJointPositionActionCfg(JointPositionActionCfg):
  """Joint position action with deploy-matched 1st-order EMA on policy output."""

  action_ema_alpha: float = DEFAULT_ACTION_EMA_ALPHA
  """EMA coefficient: a_f = (1-α) a_f + α a. α<=0 disables."""

  def build(self, env: ManagerBasedRlEnv) -> EmaJointPositionAction:
    return EmaJointPositionAction(self, env)


class EmaJointPositionAction(JointPositionAction):
  """EMA-filter policy actions before scale/offset, matching deploy JointAction.

  - Motor targets (processed) use filtered actions.
  - ``raw_action`` stays the unfiltered network output so ``last_action`` obs
    matches deploy ``action_manager->action()`` (also unfiltered).
  """

  cfg: EmaJointPositionActionCfg

  def __init__(self, cfg: EmaJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._ema_alpha = float(cfg.action_ema_alpha)
    self._ema_actions = torch.zeros_like(self._raw_actions)
    self._ema_initialized = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions

    if self._ema_alpha <= 0.0:
      self._processed_actions = self._raw_actions * self._scale + self._offset
      return

    init_mask = ~self._ema_initialized
    if torch.any(init_mask):
      self._ema_actions[init_mask] = actions[init_mask]
      self._ema_initialized[init_mask] = True

    one_minus = 1.0 - self._ema_alpha
    self._ema_actions.mul_(one_minus).add_(actions, alpha=self._ema_alpha)
    self._processed_actions = self._ema_actions * self._scale + self._offset

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._ema_actions[env_ids] = 0.0
    self._ema_initialized[env_ids] = False
