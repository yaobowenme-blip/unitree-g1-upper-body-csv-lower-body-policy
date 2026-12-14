from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
    unitree_g1_loco_traffic_waist_flat_env_cfg,
    unitree_g1_loco_traffic_waist_rough_env_cfg,
)
from .rl_cfg import unitree_g1_loco_traffic_waist_ppo_runner_cfg

register_mjlab_task(
    task_id="Unitree-G1-LOCO-Traffic-Waist-Rough",
    env_cfg=unitree_g1_loco_traffic_waist_rough_env_cfg(),
    play_env_cfg=unitree_g1_loco_traffic_waist_rough_env_cfg(play=True),
    rl_cfg=unitree_g1_loco_traffic_waist_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Unitree-G1-LOCO-Traffic-Waist-Flat",
    env_cfg=unitree_g1_loco_traffic_waist_flat_env_cfg(),
    play_env_cfg=unitree_g1_loco_traffic_waist_flat_env_cfg(play=True),
    rl_cfg=unitree_g1_loco_traffic_waist_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
