# checks each rep for good/bad form based on joint angles
# each exercise defines its own rules (see exercises/squat.py etc.) and
# thresholds get stricter at higher difficulty levels

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np

from exercises.base import Exercise, FormRule

NUM_LANDMARKS = 33


def _frame_to_points(frame):
    # mediapipe gives us 33 landmarks flattened to (99,). reshape to (33, 3).
    return frame.reshape(NUM_LANDMARKS, 3)


def compute_angle_2d(p1, p2, p3):
    # angle at vertex p2 between rays going to p1 and p3, in degrees.
    # only using x/y here. tried 3d with mediapipe's z but z is too noisy
    # to be useful for form critique.
    a = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=float)
    b = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    cos_t = np.dot(a, b) / (na * nb)
    cos_t = np.clip(cos_t, -1.0, 1.0)  # arccos hates values slightly outside [-1,1]
    return float(np.degrees(np.arccos(cos_t)))


def measure_rule_angle(frame, rule):
    # each FormRule tells us which 3 landmarks to use
    pts = _frame_to_points(frame)
    a_idx, b_idx, c_idx = rule.angle_landmarks
    return compute_angle_2d(pts[a_idx], pts[b_idx], pts[c_idx])


@dataclass
class RuleEvaluation:
    rule_name: str
    angle: float           # what we measured
    ok: bool               # true = passed
    message: Optional[str] # only set if failed
    tip: Optional[str]


@dataclass
class RepFeedback:
    rep_index: int         # 1st, 2nd, 3rd rep etc.
    frame: int             # video frame at the bottom of this rep
    evaluations: List[RuleEvaluation]

    @property
    def issues(self):
        # only the failed ones - handy for showing in the UI
        return [e for e in self.evaluations if not e.ok]


def evaluate_form(landmarks, rep_indices, exercise, difficulty="beginner"):
    # for each detected rep, check every form rule and record the result
    feedback = []
    for rep_num, frame_idx in enumerate(rep_indices, start=1):
        if frame_idx < 0 or frame_idx >= landmarks.shape[0]:
            continue
        frame = landmarks[frame_idx]
        if np.any(np.isnan(frame)):
            # skip if mediapipe missed this frame (usually at video edges)
            continue

        evals = []
        for rule in exercise.form_rules:
            if rule.check_at != "bottom":
                # only checking at rep bottoms for now
                # (could add "top" and "always" later if we need them)
                continue
            angle = measure_rule_angle(frame, rule)
            if np.isnan(angle):
                continue
            lo, hi = rule.threshold_for(difficulty)
            ok = (angle >= lo) and (angle <= hi)
            message = None
            if not ok:
                message = rule.error_message.format(angle=f"{angle:.0f}")
            evals.append(RuleEvaluation(
                rule_name=rule.name,
                angle=angle,
                ok=ok,
                message=message,
                tip=rule.tip if not ok else None,
            ))

        feedback.append(RepFeedback(
            rep_index=rep_num,
            frame=int(frame_idx),
            evaluations=evals,
        ))
    return feedback


def summarize_feedback(feedback):
    # count how many reps failed each rule, for the summary display
    # (e.g. "3 of 5 reps flagged for depth")
    counts = {}
    for rep in feedback:
        for ev in rep.issues:
            counts[ev.rule_name] = counts.get(ev.rule_name, 0) + 1
    return counts
