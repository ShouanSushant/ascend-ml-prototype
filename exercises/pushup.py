# pushup plugin - very similar to squat but tracks shoulder y and elbow angle instead

import numpy as np
from exercises.base import Exercise, FormRule

# landmark indices from mediapipe blazepose
LEFT_EAR = 7
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
LEFT_WRIST = 15
LEFT_HIP = 23
LEFT_ANKLE = 27
NUM_LANDMARKS = 33


def extract_signal(landmarks):
    # same idea as squats but with shoulders instead of hips
    # in a pushup shoulders go down when you lower yourself
    num_frames = landmarks.shape[0]
    sh_y = []
    for i in range(num_frames):
        frame = landmarks[i]
        if np.any(np.isnan(frame)):
            sh_y.append(np.nan)
            continue
        pts = frame.reshape(NUM_LANDMARKS, 3)
        sh_y.append((pts[LEFT_SHOULDER, 1] + pts[RIGHT_SHOULDER, 1]) / 2.0)
    sh_y = np.array(sh_y, dtype=float)
    if np.any(np.isnan(sh_y)):
        good = ~np.isnan(sh_y)
        if good.sum() >= 2:
            sh_y = np.interp(
                np.arange(len(sh_y)),
                np.flatnonzero(good),
                sh_y[good],
            )
        else:
            return np.zeros_like(sh_y)
    window = 5
    kernel = np.ones(window) / window
    smooth = np.convolve(sh_y, kernel, mode="same")
    return -smooth


# depth check - elbow angle
_DEPTH_RULE = FormRule(
    name="depth",
    angle_landmarks=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    thresholds_by_difficulty={
        "beginner":     (0.0, 130.0),
        "intermediate": (0.0, 100.0),
        "advanced":     (0.0,  80.0),  # chest basically on the floor
    },
    error_message="Shallow rep -- elbow bent only to {angle} deg. Go lower.",
    tip="Lower your chest toward the floor; keep elbows tucked at ~45 deg from your body.",
    check_at="bottom",
)

# body straightness - are your hips sagging?
# shoulder-hip-ankle angle should be near 180 (straight line)
_BODY_LINE_RULE = FormRule(
    name="body_line",
    angle_landmarks=(LEFT_SHOULDER, LEFT_HIP, LEFT_ANKLE),
    thresholds_by_difficulty={
        "beginner":     (150.0, 210.0),  # allows some sag / pike
        "intermediate": (160.0, 200.0),
        "advanced":     (170.0, 190.0),  # tight plank
    },
    error_message="Body not straight at the bottom (shoulder-hip-ankle angle = {angle} deg).",
    tip="Brace your core and squeeze your glutes -- a straight line from shoulders to heels.",
    check_at="bottom",
)

# neck position - are you tucking or craning?
# ear-shoulder-hip angle should also be near 180 (head in line with body)
_NECK_RULE = FormRule(
    name="neck_position",
    angle_landmarks=(LEFT_EAR, LEFT_SHOULDER, LEFT_HIP),
    thresholds_by_difficulty={
        "beginner":     (140.0, 220.0),
        "intermediate": (150.0, 210.0),
        "advanced":     (160.0, 200.0),
    },
    error_message="Head out of line with body ({angle} deg) -- avoid dropping or craning.",
    tip="Keep a neutral neck. Look at the floor a few inches in front of your hands.",
    check_at="bottom",
)


pushup = Exercise(
    name="pushup",
    display_name="Pushup",
    signal_extractor=extract_signal,
    default_min_seconds=0.65,  # pushups tend to be faster than squats
    default_prominence=0.25,
    default_max_depth=0.55,
    form_rules=[_DEPTH_RULE, _BODY_LINE_RULE, _NECK_RULE],
    description="Standard pushup. Film from the side so the camera sees the full shoulder-hip-ankle line.",
    # for live FSM: elbow angle
    # arms extended = ~170-180, chest near floor = ~70-90
    rep_landmarks=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    rep_down_angle=100.0,
    rep_up_angle=150.0,
)
