"""Historical J: six controls, convex lot planning, and weighted hybrid PPO.

The three planning imports are usable without installing PyTorch. The PPO
model is available as hedging.j.learner.HeadwiseLearner, and the replay
interface as hedging.j.runtime.DecisionTurn, decide and rollout.
"""

from .continuous import ControlConfig
from .planning import continue_plan, control_config, snapshot_from_row

__all__ = ["ControlConfig", "continue_plan", "control_config", "snapshot_from_row"]
