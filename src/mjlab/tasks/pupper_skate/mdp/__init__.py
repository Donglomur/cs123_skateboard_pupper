"""Pupper skateboard task MDP terms."""

from mjlab.tasks.pupper_gait.mdp import *  # noqa: F401, F403

from .commands import (  # noqa: F401
  BoardHeadingHoldCommand,
  BoardHeadingHoldCommandCfg,
  SteerVelocityCommand,
  SteerVelocityCommandCfg,
)
from .events import (  # noqa: F401
  reset_tripod_layout,
  scale_joint_drag,
  slope_gravity,
)
from .observations import (  # noqa: F401
  board_pose_in_robot_frame,
  contact_flags,
  cycle_phase,
  deck_roll_state,
)
from .rewards import (  # noqa: F401
  board_alignment,
  board_creep,
  board_fore_aft,
  board_heading_hold,
  board_progress,
  board_side_creep,
  board_speed_l2,
  board_turn_progress,
  board_yaw_rate_l2,
  contact_count,
  deck_feet_slide,
  deck_foot_unloaded,
  deck_roll_l2,
  feet_slide,
  foot_height_over,
  foot_idle_air,
  foot_reach,
  gravity_tracking,
  joint_speed_over_limit,
  push_stride,
  push_stroke,
  short_stride,
  stance_pose,
  torque_saturation,
  track_board_velocity,
  track_board_yaw_rate,
)
from .terminations import (  # noqa: F401
  base_near_deck,
  board_drift,
  board_drifted,
  board_fore_aft_offset,
  board_lateral_offset,
  board_slid,
  board_slide,
  contact_held,
  contact_lost,
)
