# main Streamlit app - ties everything together
# has two modes: upload a video, or live webcam

import os
import tempfile

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pose_extraction import extract_pose_from_video
from pose_viz import plot_skeleton_from_landmarks
from rep_counter import count_reps_from_signal

from exercises import (
    list_exercises,
    get_exercise_by_display_name,
    DIFFICULTIES,
)
from form_critique import evaluate_form, summarize_feedback
from live_mode import render_live_mode


st.set_page_config(page_title="Ascend rep counter (prototype)", layout="centered")
st.title("Ascend - Rep Counter (Prototype)")

# upload video vs live webcam
mode = st.radio(
    "Mode",
    ["Upload video", "Live webcam"],
    horizontal=True,
    help="Upload: analyze an existing video file. Live: real-time camera feed.",
)

# exercise picker (squat / pushup / etc)
exercises = list_exercises()
display_names = [ex.display_name for ex in exercises]

col_ex, col_diff = st.columns(2)
with col_ex:
    chosen_display = st.selectbox("Exercise", display_names, index=0)
with col_diff:
    chosen_difficulty = st.selectbox("Difficulty", list(DIFFICULTIES), index=0)

exercise = get_exercise_by_display_name(chosen_display)
if exercise.description:
    st.caption(exercise.description)


# live mode = totally different flow, hand off to live_mode.py and bail out
if mode == "Live webcam":
    render_live_mode(exercise, chosen_difficulty)
    st.stop()


# --- everything below is the upload-a-video flow ---

st.sidebar.header("Rep counter tuning")
min_squat_seconds = st.sidebar.slider(
    "Min time between reps (seconds)",
    0.3, 2.0, float(exercise.default_min_seconds), 0.05,
    key=f"min_seconds_{exercise.name}",
)
min_prominence = st.sidebar.slider(
    "Min prominence (rep must stand out)",
    0.05, 0.60, float(exercise.default_prominence), 0.01,
    key=f"prominence_{exercise.name}",
)
max_depth_value = st.sidebar.slider(
    "Max depth value (rep bottom must reach below this)",
    0.30, 0.80, float(exercise.default_max_depth), 0.05,
    key=f"max_depth_{exercise.name}",
)

# speed vs accuracy for pose extraction
st.sidebar.header("Processing speed")
speed_mode = st.sidebar.radio(
    "Quality vs. speed",
    ["Fast", "Balanced", "Accurate"],
    index=0,
    help=(
        "Fast: stride 3 + lite model + 480p resize (~8x faster). "
        "Balanced: stride 2 + lite model + 720p (~4x faster). "
        "Accurate: stride 1 + medium model + original size (slowest)."
    ),
)
SPEED_SETTINGS = {
    "Fast":     {"frame_stride": 3, "model_complexity": 0, "resize_width": 480},
    "Balanced": {"frame_stride": 2, "model_complexity": 0, "resize_width": 720},
    "Accurate": {"frame_stride": 1, "model_complexity": 1, "resize_width": None},
}
speed_cfg = SPEED_SETTINGS[speed_mode]

uploaded_video = st.file_uploader(
    "Upload a short workout video (MP4/MOV/AVI)", type=["mp4", "mov", "avi"]
)

if uploaded_video is not None:
    st.subheader("Video Input")
    st.video(uploaded_video)

    # write to a temp file so opencv can open it (opencv can't read from a stream directly)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_video.read())
        tmp_path = tmp.name

    # progress bar so it doesn't look frozen while mediapipe is chewing on the video
    progress_container = st.empty()
    status_container = st.empty()
    progress_container.progress(0.0)
    status_container.caption(f"Extracting pose ({speed_mode.lower()} mode)...")

    def on_progress(current, total):
        pct = max(0.0, min(1.0, current / max(total, 1)))
        progress_container.progress(pct)
        status_container.caption(
            f"Extracting pose ({speed_mode.lower()} mode): {int(pct*100)}% "
            f"({current}/{total} frames)"
        )

    landmarks, fps = extract_pose_from_video(
        tmp_path,
        model_complexity=speed_cfg["model_complexity"],
        frame_stride=speed_cfg["frame_stride"],
        resize_width=speed_cfg["resize_width"],
        progress_callback=on_progress,
    )

    status_container.caption("Counting reps and evaluating form...")

    if landmarks.shape[0] == 0:
        # couldn't get any frames out - bad video probably
        progress_container.empty()
        status_container.empty()
        st.error("No frames extracted. Try another video.")
        os.remove(tmp_path)
        st.stop()

    # get the 1D signal for whichever exercise we picked
    signal = exercise.signal_extractor(landmarks)
    reps, norm_signal, depth_thresh, rep_indices = count_reps_from_signal(
        signal, fps,
        min_squat_seconds=min_squat_seconds,
        min_prominence=min_prominence,
        max_depth_value=max_depth_value,
    )
    os.remove(tmp_path)

    progress_container.empty()
    status_container.empty()

    st.subheader("Results")
    st.write(f"Detected {exercise.display_name.lower()} reps: **{reps}**")

    if reps > 0 and len(rep_indices) > 0:
        # depth relative to the person's best rep in this session
        rep_depths = 1.0 - norm_signal[rep_indices]
        full_depth = float(np.max(rep_depths))
        avg_depth = float(np.mean(rep_depths))
        shallow_threshold = 0.6 * full_depth
        shallow_rep_indices = [i+1 for i,d in enumerate(rep_depths) if d < shallow_threshold]

        st.markdown("**Depth Feedback (relative to your best rep):**")
        st.write(f"- Avg depth: ~{avg_depth/(full_depth+1e-6)*100:.0f}% of best rep")
        st.write(f"- Deepest rep: ~100% (by definition)")
        st.write(f"- Shallow threshold: ~{shallow_threshold/(full_depth+1e-6)*100:.0f}% of best")
        if shallow_rep_indices:
            st.write("Reps that look shallow (relative):", shallow_rep_indices)
        else:
            st.write("No reps look shallow relative to your best one.")

        # timing / tempo
        st.markdown("**Tempo:**")
        rep_times_sec = np.array(rep_indices) / fps
        if len(rep_times_sec) > 1:
            rep_durations = np.diff(rep_times_sec)
            avg_tempo = float(np.mean(rep_durations))
            tempo_std = float(np.std(rep_durations))
            # cheap heuristic for "consistent" vs not
            if tempo_std < 0.3:
                tempo_label = "very consistent"
            elif tempo_std < 0.6:
                tempo_label = "fairly consistent"
            else:
                tempo_label = "inconsistent"
            st.write(f"- Avg time per rep: {avg_tempo:.2f} s")
            st.write(f"- Tempo consistency: {tempo_label} (std = {tempo_std:.2f} s)")
        else:
            st.write("- Not enough reps to estimate tempo.")

        # angle-based form check (this is the "getting critiqued" part)
        st.markdown(f"**Form Critique ({chosen_difficulty}):**")
        feedback = evaluate_form(landmarks, rep_indices, exercise, difficulty=chosen_difficulty)
        summary = summarize_feedback(feedback)
        if not exercise.form_rules:
            st.info("No angle-based form rules defined for this exercise yet.")
        elif not summary:
            st.success("Form looks clean at this difficulty level. Nice work.")
        else:
            for rule_name, count in summary.items():
                st.write(f"- {count} of {reps} reps flagged for **{rule_name}**")
            with st.expander("Per-rep form details"):
                for rep in feedback:
                    if not rep.issues:
                        st.write(f"Rep {rep.rep_index}: ok")
                        continue
                    st.write(f"Rep {rep.rep_index} (frame {rep.frame}):")
                    for ev in rep.issues:
                        st.write(f"  - {ev.message}")
                        if ev.tip:
                            st.caption(f"    tip: {ev.tip}")

        # debug table so we can see what got counted
        st.markdown("**Per-rep debug info:**")
        df = pd.DataFrame({
            "rep":       np.arange(1, len(rep_indices) + 1),
            "frame":     rep_indices,
            "time_s":    rep_times_sec,
            "depth_rel": rep_depths / (full_depth + 1e-6),
        })
        st.dataframe(df)

        # cheap confidence estimate - mix of depth consistency and average depth
        depth_std = float(np.std(rep_depths))
        depth_std_norm = depth_std / (avg_depth + 1e-6)
        consistency = 1.0 - np.clip(depth_std_norm, 0.0, 1.0)
        raw_conf = 0.4 * (avg_depth / (full_depth + 1e-6)) + 0.6 * consistency
        confidence = float(np.clip(raw_conf, 0.0, 1.0))
        st.markdown("**Overall Confidence (rough):**")
        st.write(f"- Estimated confidence: {confidence * 100:.0f}%")
    else:
        st.info("Reps not detected. Try lowering the prominence slider or raising max depth.")

    # skeleton preview - pick a frame near the middle of the workout
    st.subheader("Pose skeleton (BlazePose landmarks)")
    if len(rep_indices) > 0:
        frame_idx = int(rep_indices[len(rep_indices) // 2])
    else:
        frame_idx = landmarks.shape[0] // 2
    frame_landmarks = landmarks[frame_idx]
    fig_skel = plot_skeleton_from_landmarks(frame_landmarks)
    st.pyplot(fig_skel)

    # motion signal chart - super handy for debugging why a rep did/didn't count
    st.subheader("Signal Visualization")
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(signal)
    axs[0].set_title("Raw motion signal")
    axs[0].set_ylabel("Signal")
    axs[1].plot(norm_signal, label="normalized")
    axs[1].axhline(depth_thresh, linestyle="--", label=f"max_depth={depth_thresh:.2f}")
    if len(rep_indices) > 0:
        axs[1].scatter(rep_indices, norm_signal[rep_indices],
                       marker="o", color="red", label="rep bottoms")
    axs[1].set_title(f"Detected reps: {reps}")
    axs[1].set_xlabel("Frame (strided)")
    axs[1].set_ylabel("Normalized")
    axs[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
else:
    st.info(f"Upload a {exercise.display_name.lower()} video to test.")
