# base classes for the exercise plugin system
# each exercise (squat, pushup, etc.) is one file in this folder that creates
# an Exercise instance. adding a new one is basically "copy squat.py, change
# some numbers, done"

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple, Optional
import numpy as np


# the 3 difficulty levels users can pick from
DIFFICULTIES = ("beginner", "intermediate", "advanced")


@dataclass
class FormRule:
    # one thing to check about the user's form (like knee angle for depth).
    # thresholds get stricter as difficulty increases
    name: str
    angle_landmarks: Tuple[int, int, int]  # (a, b, c) - angle at vertex b
    thresholds_by_difficulty: Dict[str, Tuple[float, float]]
    error_message: str  # what we show the user if the rule fails
    check_at: str = "bottom"  # only "bottom" is wired up for now
    tip: Optional[str] = None  # optional coaching tip

    def threshold_for(self, difficulty):
        # fall back to beginner if the difficulty isn't defined (shouldn't happen)
        return self.thresholds_by_difficulty.get(
            difficulty,
            self.thresholds_by_difficulty.get("beginner"),
        )


# function type ---- takes landmarks array, returns 1D signal
SignalExtractor = Callable[[np.ndarray], np.ndarray]


@dataclass
class Exercise:
    # everything the rest of the app needs to know about one exercise
    name: str  # machine name like "squat"
    display_name: str  # what shows in the UI
    signal_extractor: SignalExtractor  # function to build the motion signal
    default_min_seconds: float = 0.85  # min time between reps
    default_prominence: float = 0.25  # for scipy find_peaks
    default_max_depth: float = 0.55  # rep bottom has to reach at least this
    form_rules: List[FormRule] = field(default_factory=list)
    description: str = ""

    # for the live webcam FSM rep counter (angle-based)
    # rep_landmarks = 3 mediapipe landmark indices (a, b, c) to compute angle at b
    # e.g. for squats: (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE) - measuring knee angle
    rep_landmarks: Optional[Tuple[int, int, int]] = None
    rep_down_angle: float = 100.0  # angle threshold for "in the down position"
    rep_up_angle: float = 160.0  # angle threshold for "back to up"
