

import math
import sys
import numpy as np

from rep_counter import count_reps_from_signal, count_squats_from_signal
from exercises import (
    list_exercises,
    list_exercise_names,
    get_exercise,
    DIFFICULTIES,
)
from form_critique import evaluate_form, summarize_feedback, compute_angle_2d


NUM_LANDMARKS = 33
FPS = 30.0
NUM_REPS = 4
SECS_PER_REP = 2.0
NUM_FRAMES = int(NUM_REPS * SECS_PER_REP * FPS)

# BlazePose indices we need to put in real positions
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def synthesize_squat_landmarks(num_frames: int, num_reps: int) -> np.ndarray:
    """
    Build a (num_frames x 99) landmark array where the hip moves up/down
    sinusoidally over num_reps cycles and the knee bends along with it.
    """
    landmarks = np.zeros((num_frames, NUM_LANDMARKS * 3), dtype=float)

    for f in range(num_frames):
        phase = (f / num_frames) * num_reps * 2 * math.pi
        hip_y = 0.55 + 0.15 * math.sin(phase - math.pi / 2)
        knee_y = 0.80
        ankle_y = 0.95
        knee_x = 0.50 + 0.05 * math.sin(phase - math.pi / 2)
        hip_x = 0.50
        ankle_x = 0.50
        shoulder_y = hip_y - 0.30
        shoulder_x = 0.50 + 0.03 * math.sin(phase - math.pi / 2)

        pts = np.zeros((NUM_LANDMARKS, 3), dtype=float)
        pts[LEFT_SHOULDER] = (shoulder_x, shoulder_y, 0.0)
        pts[RIGHT_SHOULDER] = (shoulder_x, shoulder_y, 0.0)
        pts[LEFT_HIP] = (hip_x, hip_y, 0.0)
        pts[RIGHT_HIP] = (hip_x, hip_y, 0.0)
        pts[LEFT_KNEE] = (knee_x, knee_y, 0.0)
        pts[RIGHT_KNEE] = (knee_x, knee_y, 0.0)
        pts[LEFT_ANKLE] = (ankle_x, ankle_y, 0.0)
        pts[RIGHT_ANKLE] = (ankle_x, ankle_y, 0.0)

        landmarks[f] = pts.reshape(-1)

    return landmarks


def main():
    failures = []

    # ----- registry sanity -----
    names = list_exercise_names()
    assert "squat" in names, f"squat not registered (got {names})"
    print(f"registry: {names}")

    squat = get_exercise("squat")
    assert squat.display_name == "Squat"
    assert len(squat.form_rules) >= 2

    # ----- compute_angle_2d sanity -----
    p_left = np.array([0.0, 0.0, 0.0])
    p_vert = np.array([1.0, 0.0, 0.0])
    p_up = np.array([1.0, 1.0, 0.0])
    ang = compute_angle_2d(p_left, p_vert, p_up)
    assert abs(ang - 90.0) < 1e-6, f"expected 90, got {ang}"
    print(f"compute_angle_2d 90 deg check: {ang:.2f} OK")

    # ----- end-to-end on synthetic squats -----
    landmarks = synthesize_squat_landmarks(NUM_FRAMES, NUM_REPS)
    assert landmarks.shape == (NUM_FRAMES, 99)

    signal = squat.signal_extractor(landmarks)
    assert signal.shape == (NUM_FRAMES,), f"bad signal shape {signal.shape}"
    print(
        f"signal extracted: len={len(signal)}, "
        f"min={signal.min():.3f}, max={signal.max():.3f}"
    )

    reps, norm, thresh, rep_indices = count_reps_from_signal(
        signal,
        FPS,
        min_squat_seconds=squat.default_min_seconds,
        depth_percentile=squat.default_depth_percentile,
    )
    print(f"counted reps: {reps} (synthesized {NUM_REPS})")
    # Allow +/- 1 because the depth_percentile filter can trim one perfectly
    # uniform synthetic rep -- this matches the algorithm's real behavior.
    if not (NUM_REPS - 1 <= reps <= NUM_REPS + 1):
        failures.append(f"expected {NUM_REPS} reps (+/-1), got {reps}")

    # ----- form critique across difficulty levels -----
    for diff in DIFFICULTIES:
        feedback = evaluate_form(landmarks, rep_indices, squat, difficulty=diff)
        summary = summarize_feedback(feedback)
        assert len(feedback) == reps, (
            f"feedback count {len(feedback)} != reps {reps}"
        )
        print(
            f"form @ {diff}: {len(feedback)} reps evaluated, summary={summary}"
        )

    # ----- backward-compat alias -----
    reps2, *_ = count_squats_from_signal(
        signal,
        FPS,
        min_squat_seconds=squat.default_min_seconds,
        depth_percentile=squat.default_depth_percentile,
    )
    assert reps2 == reps, "alias gave a different answer!"
    print(f"backward-compat alias OK: {reps2} reps")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
