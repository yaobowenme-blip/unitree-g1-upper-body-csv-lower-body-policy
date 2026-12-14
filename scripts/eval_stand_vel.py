#!/usr/bin/env python3
"""Eval-only leg joint-velocity stats on a trained g1_loco_traffic checkpoint.

Logging-only: does NOT add to reward. Per env-step samples are accumulated for
``traffic_gesture`` and ``stand_default`` separately. TensorBoard logs per-batch
means; final mean / p95 / max are computed once over ALL accumulated samples
(not mean-of-batch-p95) and written to a per-policy-mode summary.

Policy modes (env / reward unchanged):
  - stochastic: ``policy(obs, stochastic_output=True)`` — same as PPO rollout;
    use this for reward weight calibration.
  - deterministic: ``policy(obs)`` mean action — deploy / ONNX对照.

Example:
  # Weight calibration (training DR + stochastic actions)
  python scripts/eval_stand_vel.py Unitree-G1-LOCO-Traffic-Flat \\
      --checkpoint-file logs/rsl_rl/g1_loco_traffic_velocity/2026-09-02_10-30-45/model_30000.pt \\
      --num-steps 2000 --num-envs 64 --policy-mode stochastic

  # Deploy-style mean action对照
  python scripts/eval_stand_vel.py Unitree-G1-LOCO-Traffic-Flat \\
      --checkpoint-file .../model_30000.pt --policy-mode deterministic

  # Optional: force play cfg (NOT training-representative)
  python scripts/eval_stand_vel.py Unitree-G1-LOCO-Traffic-Flat \\
      --checkpoint-file .../model_30000.pt --use-play-cfg True
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from src.assets.robots.unitree_g1.g1_loco_traffic_constants import G1_LEG_ACTUATOR_EXPR

EVAL_MODE_STAND_DEFAULT = 1
EVAL_MODE_TRAFFIC_GESTURE = 2
EVAL_MODE_NAMES = {
  EVAL_MODE_STAND_DEFAULT: "stand_default",
  EVAL_MODE_TRAFFIC_GESTURE: "traffic_gesture",
}
EVAL_MODES = (EVAL_MODE_STAND_DEFAULT, EVAL_MODE_TRAFFIC_GESTURE)
MODE_NAMES = EVAL_MODE_NAMES

PolicyMode = Literal["deterministic", "stochastic"]


@dataclass
class ModeStats:
  """CPU-side sample buffers for one traffic mode."""

  raw: list[torch.Tensor] = field(default_factory=list)
  norm: list[torch.Tensor] = field(default_factory=list)

  def add(self, raw: torch.Tensor, norm: torch.Tensor) -> None:
    if raw.numel() == 0:
      return
    self.raw.append(raw.detach().float().cpu())
    self.norm.append(norm.detach().float().cpu())

  def concat(self) -> tuple[np.ndarray, np.ndarray]:
    if not self.raw:
      return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    raw = torch.cat(self.raw).numpy().astype(np.float64)
    norm = torch.cat(self.norm).numpy().astype(np.float64)
    return raw, norm

  @property
  def n_samples(self) -> int:
    return int(sum(t.numel() for t in self.raw))


@dataclass(frozen=True)
class EvalStandVelConfig:
  checkpoint_file: Path
  """Path to .pt checkpoint (e.g. model_30000.pt)."""
  num_steps: int = 2000
  """Environment steps to roll out."""
  num_envs: int = 64
  device: str | None = None
  output_dir: Path | None = None
  """Base output dir (default: <checkpoint_dir>/stand_vel_eval).
  Summary/TB land under <output_dir>/<policy_mode>/."""
  policy_mode: PolicyMode = "stochastic"
  """Action sampling: stochastic = PPO rollout; deterministic = mean / deploy."""
  use_play_cfg: bool = False
  """If True, load play env cfg (disables some DR). Default False = training cfg."""
  stand_default_prob: float | None = None
  traffic_gesture_prob: float | None = None
  locomotion_prob: float | None = None
  """Mode mix overrides. Default None keeps training TRAFFIC_LOCO_PARAMS (0.4/0.1/0.5)."""
  tb_log_interval: int = 1
  """Log batch means to TensorBoard every N steps."""


def _print_distribution_audit(
  env_cfg,
  *,
  use_play_cfg: bool,
  policy_mode: PolicyMode,
  mode_probs: dict[str, float],
) -> None:
  print("[audit] use_play_cfg:", use_play_cfg)
  print("[audit] policy_mode:", policy_mode)
  print("[audit] mode_probs:", mode_probs)
  print("[audit] events:", sorted(env_cfg.events.keys()))
  actor = env_cfg.observations.get("actor")
  print(
    "[audit] actor.enable_corruption:",
    getattr(actor, "enable_corruption", None),
  )
  for key in (
    "push_robot",
    "base_com",
    "foot_friction",
    "encoder_bias",
    "traffic_loco_control",
  ):
    print(f"[audit] event[{key}]:", "ON" if key in env_cfg.events else "OFF")


def _resolve_leg_joint_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot = env.scene["robot"]
  joint_ids, joint_names = robot.find_joints(
    list(G1_LEG_ACTUATOR_EXPR),
    preserve_order=True,
  )
  if len(joint_ids) != 12:
    raise RuntimeError(
      f"Expected 12 leg joints from {G1_LEG_ACTUATOR_EXPR}, got "
      f"{len(joint_ids)}: {joint_names}"
    )
  print(f"[INFO] leg joints ({len(joint_names)}): {joint_names}")
  return torch.tensor(joint_ids, device=env.device, dtype=torch.long)


def _get_mode(env: ManagerBasedRlEnv) -> torch.Tensor:
  ctrl = getattr(env, "_traffic_loco_controller", None)
  if ctrl is None:
    raise RuntimeError(
      "TrafficLocoController missing; is this Unitree-G1-LOCO-Traffic-* ?"
    )
  return ctrl.mode


def _summarize(arr: np.ndarray) -> dict[str, float]:
  if arr.size == 0:
    return {"n": 0.0, "mean": float("nan"), "p95": float("nan"), "max": float("nan")}
  return {
    "n": float(arr.size),
    "mean": float(np.mean(arr)),
    "p95": float(np.quantile(arr, 0.95)),
    "max": float(np.max(arr)),
  }


def _write_summary(
  path: Path,
  *,
  checkpoint: Path,
  num_steps: int,
  num_envs: int,
  mode_probs: dict[str, float],
  use_play_cfg: bool,
  policy_mode: PolicyMode,
  stats: dict[int, ModeStats],
) -> None:
  lines = [
    "stand_vel_eval_summary",
    f"checkpoint: {checkpoint}",
    f"num_steps: {num_steps}",
    f"num_envs: {num_envs}",
    f"policy_mode: {policy_mode}",
    f"use_play_cfg: {use_play_cfg}",
    f"mode_probs: {mode_probs}",
    "metric_raw: sum(joint_vel**2) over 12 leg joints",
    "metric_norm: sqrt(sum(joint_vel**2))",
    "note: mean/p95/max are global over all accumulated active samples",
    "note: logging-only; not applied to reward",
    "note: default use_play_cfg=False keeps training DR + mode mix",
    "note: stochastic = PPO rollout sampling (use for reward weight calibration)",
    "note: deterministic = mean action (deploy / ONNX对照)",
    "",
  ]
  for mode_id in EVAL_MODES:
    name = MODE_NAMES[mode_id]
    raw, norm = stats[mode_id].concat()
    raw_s = _summarize(raw)
    norm_s = _summarize(norm)
    lines.append(f"[{name}]")
    lines.append(f"n_samples: {int(raw_s['n'])}")
    lines.append(f"raw_mean: {raw_s['mean']:.8g}")
    lines.append(f"raw_p95: {raw_s['p95']:.8g}")
    lines.append(f"raw_max: {raw_s['max']:.8g}")
    lines.append(f"norm_mean: {norm_s['mean']:.8g}")
    lines.append(f"norm_p95: {norm_s['p95']:.8g}")
    lines.append(f"norm_max: {norm_s['max']:.8g}")
    lines.append("")
  path.write_text("\n".join(lines), encoding="utf-8")
  print(path.read_text(encoding="utf-8"))
  print(f"[ok] {path}")


def _policy_actions(policy, obs, policy_mode: PolicyMode) -> torch.Tensor:
  """Match PPO.act sampling when stochastic; mean action when deterministic."""
  if policy_mode == "stochastic":
    return policy(obs, stochastic_output=True)
  return policy(obs)


def run_eval(task_id: str, cfg: EvalStandVelConfig) -> Path:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  ckpt = cfg.checkpoint_file.resolve()
  if not ckpt.is_file():
    raise FileNotFoundError(ckpt)

  # Default: training env (play=False) so DR / mode sampling match train.
  # play=True would: disable obs corruption, drop push_robot & base_com, clear
  # curriculum, and force traffic_gesture_prob=1.0 — NOT train-representative.
  env_cfg = load_env_cfg(task_id, play=cfg.use_play_cfg)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = cfg.num_envs

  traffic_evt = env_cfg.events.get("traffic_loco_control")
  if traffic_evt is None:
    raise RuntimeError("env cfg missing events['traffic_loco_control']")

  loco_p = (
    float(cfg.locomotion_prob)
    if cfg.locomotion_prob is not None
    else float(traffic_evt.params.get("locomotion_prob", 0.4))
  )
  stand_p = (
    float(cfg.stand_default_prob)
    if cfg.stand_default_prob is not None
    else float(traffic_evt.params.get("stand_default_prob", 0.1))
  )
  gest_p = (
    float(cfg.traffic_gesture_prob)
    if cfg.traffic_gesture_prob is not None
    else float(traffic_evt.params.get("traffic_gesture_prob", 0.5))
  )
  if abs(loco_p + stand_p + gest_p - 1.0) > 1e-5:
    raise ValueError(
      "locomotion_prob + stand_default_prob + traffic_gesture_prob must sum to 1.0, "
      f"got {loco_p + stand_p + gest_p}"
    )
  traffic_evt.params["locomotion_prob"] = loco_p
  traffic_evt.params["stand_default_prob"] = stand_p
  traffic_evt.params["traffic_gesture_prob"] = gest_p

  # Ensure stand_still_joint_vel cannot affect this eval even if configured.
  if "stand_still_joint_vel" in env_cfg.rewards:
    env_cfg.rewards["stand_still_joint_vel"].weight = 0.0

  mode_probs = {
    "locomotion": loco_p,
    "stand_default": stand_p,
    "traffic_gesture": gest_p,
  }
  _print_distribution_audit(
    env_cfg,
    use_play_cfg=cfg.use_play_cfg,
    policy_mode=cfg.policy_mode,
    mode_probs=mode_probs,
  )

  base_out = (cfg.output_dir or (ckpt.parent / "stand_vel_eval")).resolve()
  out_dir = base_out / cfg.policy_mode
  out_dir.mkdir(parents=True, exist_ok=True)

  os.environ.setdefault("MUJOCO_GL", "egl")
  warp_cache = Path.cwd() / ".cache" / "warp"
  warp_cache.mkdir(parents=True, exist_ok=True)
  os.environ.setdefault("WARP_CACHE_PATH", str(warp_cache))

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  base_env: ManagerBasedRlEnv = env.unwrapped

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  leg_ids = _resolve_leg_joint_ids(base_env)
  stats = {m: ModeStats() for m in EVAL_MODES}
  writer = SummaryWriter(log_dir=str(out_dir / "tb"))

  obs, _ = env.reset()
  print(
    f"[INFO] eval stand_vel  ckpt={ckpt.name}  steps={cfg.num_steps}  "
    f"envs={cfg.num_envs}  device={device}  policy_mode={cfg.policy_mode}  "
    f"use_play_cfg={cfg.use_play_cfg}  "
    f"modes loco={loco_p} stand={stand_p} gesture={gest_p}"
  )

  try:
    for step_i in range(cfg.num_steps):
      with torch.inference_mode():
        actions = _policy_actions(policy, obs, cfg.policy_mode)
        obs, _, _, extras = env.step(actions)

      mode = _get_mode(base_env)
      robot = base_env.scene["robot"]
      qd = robot.data.joint_vel[:, leg_ids]
      raw = torch.sum(torch.square(qd), dim=1)
      norm = torch.sqrt(raw)

      batch_means: dict[str, float] = {}
      for mode_id in EVAL_MODES:
        mask = mode == mode_id
        if not torch.any(mask):
          continue
        raw_m = raw[mask]
        norm_m = norm[mask]
        stats[mode_id].add(raw_m, norm_m)
        name = MODE_NAMES[mode_id]
        batch_means[f"{name}/raw_mean"] = float(raw_m.mean().item())
        batch_means[f"{name}/norm_mean"] = float(norm_m.mean().item())
        batch_means[f"{name}/n_active"] = float(raw_m.numel())

      if step_i % cfg.tb_log_interval == 0:
        for k, v in batch_means.items():
          writer.add_scalar(f"stand_vel_batch/{k}", v, step_i)
        # Active ratio this step (process monitor only).
        for mode_id in EVAL_MODES:
          name = MODE_NAMES[mode_id]
          writer.add_scalar(
            f"stand_vel_batch/{name}/active_ratio",
            float((mode == mode_id).float().mean().item()),
            step_i,
          )

      if (step_i + 1) % max(1, cfg.num_steps // 10) == 0 or step_i == 0:
        print(
          f"[step {step_i + 1}/{cfg.num_steps}] "
          + " ".join(
            f"{MODE_NAMES[m]}={stats[m].n_samples}" for m in EVAL_MODES
          )
        )
  finally:
    writer.flush()
    writer.close()
    env.close()

  summary_path = out_dir / f"stand_vel_eval_summary_{cfg.policy_mode}.txt"
  _write_summary(
    summary_path,
    checkpoint=ckpt,
    num_steps=cfg.num_steps,
    num_envs=cfg.num_envs,
    mode_probs={
      "locomotion": loco_p,
      "stand_default": stand_p,
      "traffic_gesture": gest_p,
    },
    use_play_cfg=cfg.use_play_cfg,
    policy_mode=cfg.policy_mode,
    stats=stats,
  )

  # Also log final globals to TB (single points).
  writer2 = SummaryWriter(log_dir=str(out_dir / "tb"))
  try:
    for mode_id in EVAL_MODES:
      name = MODE_NAMES[mode_id]
      raw, norm = stats[mode_id].concat()
      for key, val in _summarize(raw).items():
        writer2.add_scalar(f"stand_vel_global/{name}/raw_{key}", val, 0)
      for key, val in _summarize(norm).items():
        writer2.add_scalar(f"stand_vel_global/{name}/norm_{key}", val, 0)
  finally:
    writer2.flush()
    writer2.close()

  return summary_path


def main() -> None:
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    EvalStandVelConfig,
    args=remaining_args,
    default=EvalStandVelConfig(
      checkpoint_file=Path(
        "logs/rsl_rl/g1_loco_traffic_velocity/2026-09-02_10-30-45/model_30000.pt"
      )
    ),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  run_eval(chosen_task, args)


if __name__ == "__main__":
  main()
