# live-mode rep counter
# tried a signal-processing version first (peak detection on hip y) but it was
# WAY too noisy on live webcam. switched to a state machine on knee angle -
# way better. idea from a few github repos + youtube tutorial
#
# basically: track knee angle each frame. if you go past the "down" threshold
# then come back past the "up" threshold, that's 1 rep. simple in theory but
# mediapipe on a real webcam is jittery so had to add a bunch of guards.

import collections
import numpy as np

NUM_LANDMARKS = 33


def _angle_2d(p1, p2, p3):
    # angle at p2 between p1 and p3, 2d only (z from mediapipe is garbage)
    a = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=float)
    b = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    cos_t = np.dot(a, b) / (na * nb)
    cos_t = np.clip(cos_t, -1.0, 1.0)  # avoid nan from float error
    return float(np.degrees(np.arccos(cos_t)))


class StreamingRepCounter:
    STATE_UP = "up"
    STATE_DOWN = "down"

    def __init__(self, exercise, fps, warmup_seconds=3.0,
                 smoothing_window=5, confirm_seconds=0.13,
                 min_down_seconds=0.35, min_swing_degrees=45.0):
        # warmup lets you get in position before it starts counting
        self.exercise = exercise
        self.fps = float(fps)
        self.warmup_frames = int(warmup_seconds * fps)
        self.smoothing_window = int(smoothing_window)
        self.confirm_frames = max(3, int(confirm_seconds * fps))
        self.min_down_frames = max(1, int(min_down_seconds * fps))
        self.min_swing_degrees = float(min_swing_degrees)

        # angle thresholds live on the Exercise plugin
        self.rep_landmarks = getattr(exercise, "rep_landmarks", None)
        self.down_angle = float(getattr(exercise, "rep_down_angle", 100.0))
        self.up_angle = float(getattr(exercise, "rep_up_angle", 160.0))
        if self.rep_landmarks is None:
            raise ValueError(f"Exercise '{exercise.name}' missing rep_landmarks.")

        # state
        self.total_frames_seen = 0
        self.state = self.STATE_UP
        self.total_count = 0
        self.last_angle = float("nan")
        self.angle_buffer = collections.deque(maxlen=self.smoothing_window)
        self.frames_past_threshold = 0
        self.down_start_frame = None
        # track max angle while UP and min while DOWN so we can measure how big
        # the movement was (rejects tiny leans that would otherwise register)
        self.max_angle_before_down = None
        self.min_angle_in_down = None

    def reset(self):
        self.total_frames_seen = 0
        self.state = self.STATE_UP
        self.total_count = 0
        self.last_angle = float("nan")
        self.angle_buffer.clear()
        self.frames_past_threshold = 0
        self.down_start_frame = None
        self.max_angle_before_down = None
        self.min_angle_in_down = None

    @property
    def in_warmup(self):
        return self.total_frames_seen < self.warmup_frames

    @property
    def warmup_remaining_seconds(self):
        return max(0.0, (self.warmup_frames - self.total_frames_seen) / self.fps)

    def _current_angle(self, landmarks_1d):
        pts = np.asarray(landmarks_1d, dtype=float).reshape(NUM_LANDMARKS, 3)
        a, b, c = self.rep_landmarks
        return _angle_2d(pts[a], pts[b], pts[c])

    def update(self, landmarks_for_frame):
        # returns list of new reps this frame (usually empty, sometimes 1)
        self.total_frames_seen += 1
        if self.in_warmup:
            return []
        landmarks = np.asarray(landmarks_for_frame, dtype=float)
        if np.any(np.isnan(landmarks)):
            # mediapipe couldn't see the person this frame
            self.frames_past_threshold = 0
            return []
        raw_angle = self._current_angle(landmarks)
        if np.isnan(raw_angle):
            return []

        # median smoothing kills 1-2 frame spikes from mediapipe glitches
        self.angle_buffer.append(raw_angle)
        angle = float(np.median(self.angle_buffer))
        self.last_angle = angle

        frame_idx = self.total_frames_seen
        results = []

        if self.state == self.STATE_UP:
            if self.max_angle_before_down is None or angle > self.max_angle_before_down:
                self.max_angle_before_down = angle
            if angle < self.down_angle:
                # need N consecutive frames past threshold to actually flip state
                # otherwise every wobble would trigger it
                self.frames_past_threshold += 1
                if self.frames_past_threshold >= self.confirm_frames:
                    self.state = self.STATE_DOWN
                    self.down_start_frame = frame_idx
                    self.min_angle_in_down = angle
                    self.frames_past_threshold = 0
            else:
                self.frames_past_threshold = 0
        else:
            # in DOWN state
            if self.min_angle_in_down is None or angle < self.min_angle_in_down:
                self.min_angle_in_down = angle
     