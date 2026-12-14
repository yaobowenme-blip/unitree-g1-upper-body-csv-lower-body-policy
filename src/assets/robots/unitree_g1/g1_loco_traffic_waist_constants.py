"""G1 loco-traffic-waist robot constants.

Upper body soft-locked (arms); waist uses G1 armature-formula PD (same as
``g1_constants`` / ``g1_12dof`` controllable waist) so policy can own
legs + waist (15 DoF).
"""

from __future__ import annotations

import re

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .g1_12dof_constants import (
  FULL_COLLISION,
  G1_ACTUATOR_4010_LOCK,
  G1_ACTUATOR_5020_LOCK,
  G1_ACTUATOR_7520_14_WITH_WAIST,
  G1_ACTUATOR_7520_22,
  G1_ACTUATOR_ANKLE,
  G1_ACTUATOR_WAIST,
  HOME_KEYFRAME_LOCO,
  get_spec,
)

# Arms locked; hips + waist_yaw (7520_14 formula); waist roll/pitch (5020*2 formula).
G1_LOCO_TRAFFIC_WAIST_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020_LOCK,
    G1_ACTUATOR_7520_14_WITH_WAIST,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010_LOCK,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_g1_loco_traffic_waist_robot_cfg() -> EntityCfg:
  """G1 with locked arms and formula-PD waist for loco-traffic-waist training."""
  return EntityCfg(
    init_state=HOME_KEYFRAME_LOCO,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=G1_LOCO_TRAFFIC_WAIST_ARTICULATION,
  )


G1_LOCO_TRAFFIC_WAIST_ACTION_SCALE: dict[str, float] = {}
for actuator in G1_LOCO_TRAFFIC_WAIST_ARTICULATION.actuators:
  assert isinstance(actuator, BuiltinPositionActuatorCfg)
  effort_limit = actuator.effort_limit
  stiffness = actuator.stiffness
  names = actuator.target_names_expr
  assert effort_limit is not None
  for name in names:
    G1_LOCO_TRAFFIC_WAIST_ACTION_SCALE[name] = 0.25 * effort_limit / stiffness

G1_LEG_WAIST_ACTUATOR_EXPR = (
  ".*_hip_.*",
  ".*_knee_.*",
  ".*_ankle_.*",
  "waist_.*",
)

_LEG_WAIST_RE = re.compile(r"(.*_(hip|knee|ankle)_.*|waist_.*)")
G1_LEG_WAIST_ACTION_SCALE = {
  key: value
  for key, value in G1_LOCO_TRAFFIC_WAIST_ACTION_SCALE.items()
  if _LEG_WAIST_RE.match(key) is not None
}
