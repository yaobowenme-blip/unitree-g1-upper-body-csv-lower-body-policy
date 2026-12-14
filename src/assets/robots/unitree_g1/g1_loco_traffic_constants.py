"""G1 loco-traffic robot constants.

Same as ``g1_12dof_constants`` except waist yaw/roll/pitch use deploy-tuned PD gains
instead of motor-formula stiffness/damping.
"""

from __future__ import annotations

import re

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .g1_12dof_constants import (
  ACTUATOR_5020,
  ACTUATOR_7520_14,
  FULL_COLLISION,
  G1_ACTUATOR_4010,
  G1_ACTUATOR_4010_LOCK,
  G1_ACTUATOR_5020,
  G1_ACTUATOR_5020_LOCK,
  G1_ACTUATOR_7520_14,
  G1_ACTUATOR_7520_22,
  G1_ACTUATOR_ANKLE,
  HOME_KEYFRAME_LOCO,
  get_spec,
)

# Manual waist PD (matches deploy/robots/g1_loco_traffic deploy.yaml indices 12/13/14).
WAIST_YAW_STIFFNESS = 200
WAIST_YAW_DAMPING = 5
WAIST_ROLL_STIFFNESS = 200
WAIST_ROLL_DAMPING = 5
WAIST_PITCH_STIFFNESS = 200
WAIST_PITCH_DAMPING = 5

G1_ACTUATOR_WAIST_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_yaw_joint",),
  stiffness=WAIST_YAW_STIFFNESS,
  damping=WAIST_YAW_DAMPING,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
)

G1_ACTUATOR_WAIST_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_roll_joint",),
  stiffness=WAIST_ROLL_STIFFNESS,
  damping=WAIST_ROLL_DAMPING,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)

G1_ACTUATOR_WAIST_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint",),
  stiffness=WAIST_PITCH_STIFFNESS,
  damping=WAIST_PITCH_DAMPING,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)

G1_LOCO_TRAFFIC_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_WAIST_YAW,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010,
    G1_ACTUATOR_WAIST_ROLL,
    G1_ACTUATOR_WAIST_PITCH,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)

G1_LOCO_TRAFFIC_ARTICULATION_LOCK = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020_LOCK,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_WAIST_YAW,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_4010_LOCK,
    G1_ACTUATOR_WAIST_ROLL,
    G1_ACTUATOR_WAIST_PITCH,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_g1_loco_traffic_robot_cfg() -> EntityCfg:
  """G1 with upper-body lock and manual waist PD for loco-traffic training."""
  return EntityCfg(
    init_state=HOME_KEYFRAME_LOCO,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=G1_LOCO_TRAFFIC_ARTICULATION_LOCK,
  )


G1_LOCO_TRAFFIC_ACTION_SCALE: dict[str, float] = {}
for actuator in G1_LOCO_TRAFFIC_ARTICULATION.actuators:
  assert isinstance(actuator, BuiltinPositionActuatorCfg)
  effort_limit = actuator.effort_limit
  stiffness = actuator.stiffness
  names = actuator.target_names_expr
  assert effort_limit is not None
  for name in names:
    G1_LOCO_TRAFFIC_ACTION_SCALE[name] = 0.25 * effort_limit / stiffness

G1_LEG_ACTUATOR_EXPR = (".*_hip_.*", ".*_knee_.*", ".*_ankle_.*")

_LEG_RE = re.compile(r".*_(hip|knee|ankle)_.*")
G1_LEG_ACTION_SCALE = {
  key: value
  for key, value in G1_LOCO_TRAFFIC_ACTION_SCALE.items()
  if _LEG_RE.match(key) is not None
}
