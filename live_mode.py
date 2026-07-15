# live webcam mode - streams video from browser through mediapipe + rep counter
# and draws the skeleton overlay + rep count on top
#
# uses streamlit-webrtc for the webcam bit. that was a rabbit hole to set up.
# needs `pip install streamlit-webrtc av` on top of the normal reqs.

import time
import numpy as np
import cv2
import mediapipe as mp
import streamlit as st

try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
    import av
    HAS_WEBRTC = True
except ImportError:
    # let the user know they need to install the extra packages
    HAS_WEBRTC = False

from streaming_rep_counter import StreamingRepCounter
from form_critique import evaluate_form

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def _make_processor_factory(exercise, difficulty, fps_estimate=30.0):
    # streamlit-webrtc wants a factory that returns a new processor per session
    class PoseProcessor(VideoProcessorBase):
        def __init__(self):
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,  # lite model - live needs to be fast
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.counter = StreamingRepCounter(exercise, fps_estimate)
            self.exercise = exercise
            self.difficulty = difficulty
            # flash message = short-lived feedback like "Good rep!" or an error
            self.flash_message = ""
            self.flash_color = (0, 255, 0)
            self.flash_until = 0.0

        def recv(self, frame):
            # runs for every incoming video frame from the browser
            img = frame.to_ndarray(format="bgr24")
            h, w = img.shape[:2]

            # mediapipe needs RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_rgb.flags.writeable = False  # small perf thing mediapipe recommends
            results = self.pose.process(img_rgb)
            img_rgb.flags.writeable = True

            pose_ok = results.pose_landmarks is not None
            if pose_ok:
                # flatten to 99-element array like our other code expects
                coords = []
                for lm in results.pose_landmarks.landmark:
                    coords.extend([lm.x, lm.y, lm.z])
                coords = np.array(coords, dtype=float)

                # feed to the state-machine rep counter
                new_reps = self.counter.update(coords)
                if new_reps:
                    # just finished a rep - check form and flash the result
                    latest_g, latest_lm = new_reps[-1]
                    fake_landmarks = latest_lm.reshape(1, -1)
                    feedback = evaluate_form(
                        fake_landmarks, [0], self.exercise,
                        difficulty=self.difficulty,
                    )
                    if feedback and feedback[0].issues:
                        first_issue = feedback[0].issues[0]
                        self.flash_message = first_issue.message
                        self.flash_color = (0, 0, 255)  # red = something wrong
                    else:
                        self.flash_message = "Good rep!"
                        self.flash_color = (0, 255, 0)  # green = clean
                    self.flash_until = time.time() + 2.5

                # draw the skeleton over the video
                mp_drawing.draw_landmarks(
                    img,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )
            else:
                # no pose - still bump the frame counter so warmup progresses
                dummy = np.full(33 * 3, np.nan, dtype=float)
                self.counter.update(dummy)

            # top HUD bar
            cv2.rectangle(img, (0, 0), (w, 90), (0, 0, 0), -1)
            if self.counter.in_warmup:
                status = f"Get ready... {self.counter.warmup_remaining_seconds:0.1f}s"
                color = (0, 255, 255)  # yellow while getting into position
            elif not pose_ok:
                status = "Move so the camera can see your whole body"
                color = (0, 165, 255)  # orange - can't detect person
            else:
                status = f"{self.exercise.display_name} | {self.difficulty} | Reps: {self.counter.total_count}"
                color = (255, 255, 255)
            cv2.putText(img, status, (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

            # smaller debug line showing angle + state (super useful for tuning)
            if pose_ok and not self.counter.in_warmup:
                debug = f"angle: {self.counter.last_angle:0.0f} deg  |  state: {self.counter.state.upper()}"
                cv2.putText(img, debug, (15, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # bottom bar - form critique flash (only shows for ~2.5s after a rep)
            if self.flash_message and time.time() < self.flash_until:
                cv2.rectangle(img, (0, h - 70), (w, h), (0, 0, 0), -1)
                cv2.putText(img, self.flash_message, (15, h - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.flash_color, 2)

            return av.VideoFrame.from_ndarray(img, format="bgr24")

    return PoseProcessor


def render_live_mode(exercise, difficulty):
    # the actual Streamlit page for live mode
    st.subheader("Live webcam mode")

    if not HAS_WEBRTC:
        st.error(
            "Live mode needs two extra packages. Run this in your venv and restart:\n\n"
            "    pip install streamlit-webrtc av\n"
        )
        return

    st.write(
        f"Doing **{exercise.display_name}** at **{difficulty}** difficulty. "
        "Click START, allow camera access, and position yourself with your "
        "**left side facing the camera**."
    )
    st.caption(
        "Rep counter uses a joint-angle state machine (knee for squats, elbow "
        "for pushups). Standing still won't count. Small movements won't either "
        f"- you have to actually bend past {exercise.rep_down_angle:.0f} deg "
        f"and come back past {exercise.rep_up_angle:.0f} deg."
    )

    processor_factory = _make_processor_factory(exercise, difficulty)

    # this is the actual webcam widget from streamlit-webrtc
    webrtc_streamer(
        key=f"live-{exercise.name}-{difficulty}",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=processor_factory,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
