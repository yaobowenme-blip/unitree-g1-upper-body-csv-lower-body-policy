#!/usr/bin/env python3
"""Batch-export RSL-RL / mjlab checkpoints (.pt) to ONNX.

ONNX files are written next to each .pt with the same stem, e.g.
  logs/.../model_20000.pt  ->  logs/.../model_20000.onnx

Example:
  # All model_*.pt under pt-dir
  python scripts/export_pt_to_onnx.py Unitree-G1-LOCO-Traffic-Flat \\
      --pt-dir logs/rsl_rl/g1_loco_traffic_velocity/2026-09-02_10-30-45

  # Explicit subset (comma-separated names relative to pt-dir; .pt optional)
  python scripts/export_pt_to_onnx.py Unitree-G1-LOCO-Traffic-Flat \\
      --pt-dir logs/rsl_rl/g1_loco_traffic_velocity/2026-09-02_10-30-45 \\
      --pts model_1000,model_2000,model_5000

  # Glob filter when --pts is omitted
  python scripts/export_pt_to_onnx.py Unitree-G1-LOCO-Traffic-Flat \\
      --pt-dir logs/rsl_rl/g1_loco_traffic_velocity/2026-09-02_10-30-45 \\
      --pattern 'model_2*.pt' --overwrite True
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends


@dataclass(frozen=True)
class ExportConfig:
  pt_dir: Path
  """Directory containing one or more *.pt checkpoints."""
  pts: str = ""
  """Comma-separated checkpoint names under --pt-dir (with or without .pt). If set, --pattern is ignored."""
  pattern: str = "model_*.pt"
  """Glob under --pt-dir when --pts is empty (non-recursive unless --recursive)."""
  recursive: bool = False
  """If true (and --pts empty), search **/<pattern> under --pt-dir."""
  overwrite: bool = False
  """Overwrite existing .onnx files."""
  attach_metadata: bool = True
  """Attach mjlab base metadata (joint names, scales, etc.) to ONNX."""
  device: str | None = None
  """Device for loading weights (default: cuda:0 if available else cpu)."""
  num_envs: int = 1
  """Env count used only to build the runner (export does not step)."""


def parse_pts(pts: str) -> tuple[str, ...]:
  if not pts or not pts.strip():
    return ()
  return tuple(p.strip() for p in pts.split(",") if p.strip())


def _normalize_pt_name(name: str) -> str:
  name = Path(name).name  # drop accidental directories
  return name if name.endswith(".pt") else f"{name}.pt"


def collect_pt_files(
  pt_dir: Path,
  *,
  pts: tuple[str, ...],
  pattern: str,
  recursive: bool,
) -> list[Path]:
  if not pt_dir.is_dir():
    raise FileNotFoundError(f"pt directory not found: {pt_dir}")

  if pts:
    files: list[Path] = []
    missing: list[str] = []
    for raw in pts:
      name = _normalize_pt_name(raw)
      path = pt_dir / name
      if path.is_file():
        files.append(path)
      else:
        missing.append(name)
    if missing:
      raise FileNotFoundError(
        f"Missing under {pt_dir}: {', '.join(missing)}"
      )
    # Preserve user order; drop duplicates.
    seen: set[Path] = set()
    ordered: list[Path] = []
    for p in files:
      if p not in seen:
        seen.add(p)
        ordered.append(p)
    return ordered

  if recursive:
    found = sorted(pt_dir.rglob(pattern))
  else:
    found = sorted(pt_dir.glob(pattern))
  return [p for p in found if p.is_file() and p.suffix == ".pt"]


def export_one(
  runner: MjlabOnPolicyRunner,
  pt_path: Path,
  onnx_path: Path,
  *,
  device: str,
  attach_metadata: bool,
  env: ManagerBasedRlEnv,
) -> None:
  runner.load(
    str(pt_path),
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  runner.export_policy_to_onnx(str(onnx_path.parent), onnx_path.name, verbose=False)
  if attach_metadata:
    metadata = get_base_metadata(env, run_path=str(pt_path))
    attach_metadata_to_onnx(str(onnx_path), metadata)


def run_export(task_id: str, cfg: ExportConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  pt_dir = cfg.pt_dir.resolve()
  pts = parse_pts(cfg.pts)
  try:
    pt_files = collect_pt_files(
      pt_dir, pts=pts, pattern=cfg.pattern, recursive=cfg.recursive
    )
  except FileNotFoundError as exc:
    raise SystemExit(str(exc)) from exc
  if not pt_files:
    raise SystemExit(
      f"No .pt files matching {cfg.pattern!r} under {pt_dir}"
      if not pts
      else f"No .pt files selected under {pt_dir}"
    )

  todo: list[tuple[Path, Path]] = []
  for pt in pt_files:
    onnx = pt.with_suffix(".onnx")
    if onnx.exists() and not cfg.overwrite:
      print(f"[skip] exists: {onnx}")
      continue
    todo.append((pt, onnx))

  if not todo:
    print("[INFO] Nothing to export.")
    return

  print(f"[INFO] task={task_id}  device={device}  exporting {len(todo)} file(s)")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = cfg.num_envs
  agent_cfg = load_rl_cfg(task_id)

  # Headless / no display: avoid viewer side effects.
  os.environ.setdefault("MUJOCO_GL", "egl")
  # Prefer a writable warp cache when ~/.cache is restricted.
  warp_cache = Path.cwd() / ".cache" / "warp"
  warp_cache.mkdir(parents=True, exist_ok=True)
  os.environ.setdefault("WARP_CACHE_PATH", str(warp_cache))

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)

  ok = 0
  try:
    for pt_path, onnx_path in todo:
      print(f"[export] {pt_path.name} -> {onnx_path.name}")
      try:
        export_one(
          runner,
          pt_path,
          onnx_path,
          device=device,
          attach_metadata=cfg.attach_metadata,
          env=env.unwrapped,
        )
        ok += 1
      except Exception as exc:
        print(f"[fail] {pt_path}: {exc}")
  finally:
    env.close()

  print(f"[done] {ok}/{len(todo)} exported under {cfg.pt_dir.resolve()}")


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
    ExportConfig,
    args=remaining_args,
    default=ExportConfig(pt_dir=Path(".")),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  run_export(chosen_task, args)


if __name__ == "__main__":
  main()
