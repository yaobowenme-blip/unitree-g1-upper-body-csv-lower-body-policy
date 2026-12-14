from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from src.assets.robots.unitree_g1.g1_loco_traffic_waist_constants import (
  G1_LEG_WAIST_ACTION_SCALE,
  G1_LEG_WAIST_ACTUATOR_EXPR,
  get_g1_loco_traffic_waist_robot_cfg,
)
from src.tasks.velocity.mdp import hold_joint_pos_targets_to_default
from src.tasks.velocity.mdp.traffic_loco_events import (
  TrafficLocoController,
  traffic_loco_mode_locomotion,
  traffic_loco_mode_stand_default,
  traffic_loco_mode_traffic_gesture,
)
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

_REPO_ROOT = Path(__file__).resolve().parents[5]
_MOTION_DIR = _REPO_ROOT / "deploy/robots/g1_loco_traffic_waist/config"

TRAFFIC_LOCO_PARAMS = {
  "traffic_enabled": True,
  "locomotion_prob": 0.4,
  "stand_default_prob": 0.1,
  "traffic_gesture_prob": 0.5,
  "motion_files": [
    str(_MOTION_DIR / "gesture_csv/gesture1_stop_auto.csv"),
    str(_MOTION_DIR / "gesture_csv/gesture2_forward_auto.csv"),
    str(_MOTION_DIR / "gesture_csv/gesture3_left_wave_auto.csv"),
    str(_MOTION_DIR / "gesture_csv/gesture4_left_wave_auto.csv"),
    str(_MOTION_DIR / "gesture_csv/gesture5_right_wave_auto.csv"),
  ],
  "random_motion_id": True,
  "motion_dt": 0.02,
  "default_hold_s": 0.02,
  "command_name": "twist",
  "log_interval_steps": 100,
  "asset_cfg": SceneEntityCfg("robot"),
}


def unitree_g1_loco_traffic_waist_rough_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Same three traffic modes as loco_traffic; policy owns legs + waist."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 48
  cfg.sim.njmax = 1000

  cfg.scene.entities = {"robot": get_g1_loco_traffic_waist_robot_cfg()}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, self_collision_cfg)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  # No action EMA for waist task (raw policy output → q_des).
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = G1_LEG_WAIST_ACTUATOR_EXPR
  joint_pos_action.scale = G1_LEG_WAIST_ACTION_SCALE

  cfg.events["hold_default_joint_targets"] = EventTermCfg(
    func=hold_joint_pos_targets_to_default,
    mode="reset",
    params={"asset_cfg": SceneEntityCfg("robot")},
  )

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.rel_standing_envs = 0.0
  twist_cmd.viz.z_offset = 1.15

  traffic_params = dict(TRAFFIC_LOCO_PARAMS)
  if play:
    traffic_params["locomotion_prob"] = 0.0
    traffic_params["stand_default_prob"] = 0.0
    traffic_params["traffic_gesture_prob"] = 1.0
    traffic_params["log_interval_steps"] = 50

  # Same three modes as g1_loco_traffic; controller still writes arms only.
  cfg.events["traffic_loco_control"] = EventTermCfg(
    func=TrafficLocoController,
    mode="step",
    params=traffic_params,
  )

  cfg.metrics["traffic_loco_mode_locomotion"] = MetricsTermCfg(
    func=traffic_loco_mode_locomotion,
  )
  cfg.metrics["traffic_loco_mode_stand_default"] = MetricsTermCfg(
    func=traffic_loco_mode_stand_default,
  )
  cfg.metrics["traffic_loco_mode_traffic_gesture"] = MetricsTermCfg(
    func=traffic_loco_mode_traffic_gesture,
  )

  cfg.viewer.body_name = "torso_link"

  cfg.observations["critic"].terms["foot_height"].params["asset_cfg"].site_names = site_names
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  # Ice-like trial: was (0.3, 1.6) in base velocity cfg. Lower to see slip.
  cfg.events["foot_friction"].params["ranges"] = (0.1, 0.3)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Legs + waist only; arms excluded (CSV / TrafficLocoController owns them).
  cfg.rewards["pose"].params["asset_cfg"].joint_names = G1_LEG_WAIST_ACTUATOR_EXPR
  cfg.rewards["pose"].params["std_standing"] = {
    ".*_hip_.*": 0.05,
    ".*_knee_.*": 0.05,
    ".*ankle.*": 0.05,
    ".*waist.*": 0.05,
  }
  # Waist std aligned with g1/env_cfgs.py; no arm terms.
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )
  # Active when cmd~0 (stand_default + traffic_gesture): legs + waist near default.
  cfg.rewards["stand_still"].params["asset_cfg"].joint_names = G1_LEG_WAIST_ACTUATOR_EXPR
  cfg.rewards["track_linear_velocity"].weight = 1

  print(
    "[INFO] g1_loco_traffic_waist mode_probs:",
    {
      "locomotion": traffic_params["locomotion_prob"],
      "stand_default": traffic_params["stand_default_prob"],
      "traffic_gesture": traffic_params["traffic_gesture_prob"],
    },
  )
  print("[INFO] g1_loco_traffic_waist rel_standing_envs:", twist_cmd.rel_standing_envs)
  print("[INFO] g1_loco_traffic_waist motion_files:", traffic_params["motion_files"])
  print(
    "[INFO] stand_still / pose joint_names (loco_traffic_waist):",
    cfg.rewards["stand_still"].params["asset_cfg"].joint_names,
  )
  print(
    "[INFO] action actuators (loco_traffic_waist):",
    cfg.actions["joint_pos"].actuator_names,
  )
  print(
    "[INFO] track_linear_velocity weight (loco_traffic_waist):",
    cfg.rewards["track_linear_velocity"].weight,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0
      cfg.sim.nconmax = None
    cfg.events.pop("base_com", None)

  return cfg


def unitree_g1_loco_traffic_waist_flat_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_loco_traffic_waist_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  cfg.observations["actor"].terms.pop("height_scan", None)
  cfg.observations["critic"].terms.pop("height_scan", None)
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg
