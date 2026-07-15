# squat exercise plugin
# signal = mean hip y (they go down when you squat)
# form rules = knee angle for depth + torso angle for lean

import numpy as np
from exercises.base import Exercise, FormRule

# mediapipe blazepose landmark indices - see the mediapipe docs
# only using left side for now; would be nice to auto-pick based on which
# side is more visible but for a side-facing squat video the left side works
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
NUM_LANDMARKS = 33


def extract_signal(landmarks):
    # signal = mean of left+right hip y, smoothed, then flipped so that going
    # DOWN in a squat = LOW signal (because rep_counter looks for local minima)
    num_frames = landmarks.shape[0]
    hip_y = []
    for i in range(num_frames):
        frame = landmarks[i]
        if np.any(np.isnan(frame)):
            hip_y.append(np.nan)
            continue
        pts = frame.reshape(NUM_LANDMARKS, 3)
        lh = pts[LEFT_HIP, 1]
        rh = pts[RIGHT_HIP, 1]
        hip_y.append((lh + rh) / 2.0)
    hip_y = np.array(hip_y, dtype=float)

    # if mediapipe dropped some frames, interpolate them so smoothing doesn't
    # blow up on NaNs
    if np.any(np.isnan(hip_y)):
        good = ~np.isnan(hip_y)
        if good.sum() >= 2:
            hip_y = np.interp(
                np.arange(len(hip_y)),
                np.flatnonzero(good),
                hip_y[good],
            )
        else:
            return np.zeros_like(hip_y)

    # small moving average - just enough to kill single-frame jitter
    window = 5
    kernel = np.ones(window) / window
    smooth = np.convolve(hip_y, kernel, mode="same")
    return -smooth  # flip so down = min


# --- form rules ---
# depth: knee angle at the bottom of the squat
# standing straight = ~180, half squat = ~120, parallel = ~90
_DEPTH_RULE = FormRule(
    name="depth",
    angle_landmarks=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    thresholds_by_difficulty={
        "beginner":     (0.0, 130.0),  # anything below quarter squat
        "intermediate": (0.0, 110.0),
        "advanced":     (0.0,  95.0),  # actually parallel or below
    },
    error_message="Shallow rep -- knee bent only to {angle} deg. Try to go deeper.",
    tip="Sit your hips back and down, keeping your chest up.",
    check_at="bottom",
)

# torso lean: shoulder-hip-knee angle. 180 = perfectly upright, small = leaning
_TORSO_RULE = FormRule(
    name="torso_lean",
    angle_landmarks=(LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
    thresholds_by_difficulty={
        "beginner":     ( 60.0, 180.0),  # anything not totally collapsed
        "intermediate": ( 80.0, 180.0),
        "advanced":     (100.0, 180.0),  # nearly upright
    },
    error_message="Torso leaning too far forward at the bottom ({angle} deg).",
    tip="Brace your core and keep your chest pointed forward, not down.",
    check_at="bottom",
)


squat = Exercise(
    name="squat",
    display_name="Squat",
    signal_extractor=extract_signal,
    default_min_seconds=0.85,
    default_prominence=0.25,
    default_max_depth=0.55,
    form_rules=[_DEPTH_RULE, _TORSO_RULE],
    description="Bodyweight squat. Film from the side (left side to camera) for best form analysis.",
    # for live mode FSM: track knee angle
    # standing straight = ~180 deg, deep squat = ~85-100 deg
    # you have to drop below rep_down_angle then rise above rep_up_angle to count 1 rep
    rep_landmarks=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    rep_down_angle=110.0,
    rep_up_angle=160.0,
)
