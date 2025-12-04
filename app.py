import os
import tempfile
from pose_viz import plot_skeleton_from_landmarks


import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pose_extraction import extract_pose_from_video
from squat_signal import extract_hip_signal
from rep_counter import count_squats_from_signal

# Basic page setup
st.set_page_config(
    page_title="Ascend squat rep counter (prototype)",
    layout="centered",
)

st.title("Ascend – Squat Rep Counter (Prototype)")
st.write(
    """
This is a basic prototype for our squat analysis feature.

Upload a short squat video and the system will:
- run pose detection
- build a hip-motion signal
- try to count reps
- give simple form notes (depth + tempo)
"""
)

# Sidebar controls for debugging / tuning
st.sidebar.header("Debug Controls")
min_squat_seconds = st.sidebar.slider(
    "Min time between reps (seconds)",
    min_value=0.3,
    max_value=1.5,
    value=0.85,  
    step=0.05,
)
depth_percentile = st.sidebar.slider(
    "Depth percentile threshold",
    min_value=40,
    max_value=90,
    value=72,  
    step=1,
)

uploaded_video = st.file_uploader(
    "Upload a short squat video (MP4/MOV/AVI)", type=["mp4", "mov", "avi"]
)

if uploaded_video is not None:
    st.subheader("Video Input")
    st.video(uploaded_video)

    # Save upload to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_video.read())
        tmp_path = tmp.name

    with st.spinner("Processing video..."):
        # 1) Pose extraction
        landmarks, fps = extract_pose_from_video(tmp_path)

        if landmarks.shape[0] == 0:
            st.error("No frames extracted. Try another video.")
            os.remove(tmp_path)
            st.stop()

        # 2) Extract motion signal
        signal = extract_hip_signal(landmarks)

        # 3) Rep counting (clustered minima)
        reps, norm_signal, depth_thresh, rep_indices = count_squats_from_signal(
            signal,
            fps,
            min_squat_seconds=min_squat_seconds,
            depth_percentile=depth_percentile,
        )

    os.remove(tmp_path)

    st.subheader("Results")
    st.write(f"Detected squats: **{reps}**")

    # --------------------------
    # Depth + tempo + debug
    # --------------------------
    shallow_rep_indices = []

    if reps > 0 and len(rep_indices) > 0:
        # norm_signal is 0–1; deeper squat = lower value -> depth = 1 - value
        rep_depths = 1.0 - norm_signal[rep_indices]

        # Per-video calibration: treat best rep as 100%
        full_depth = float(np.max(rep_depths))        # best rep this clip
        avg_depth = float(np.mean(rep_depths))
        min_depth = float(np.min(rep_depths))

        # shallow = less than X% of best rep in this session
        shallow_threshold = 0.6 * full_depth          # can tweak 0.6–0.7

        for i, depth in enumerate(rep_depths):
            if depth < shallow_threshold:
                shallow_rep_indices.append(i + 1)      # 1-based rep index

        st.markdown("**Depth Feedback (relative to your best rep):**")
        st.write(f"- Avg depth: ~{avg_depth / full_depth * 100:.0f}% of best rep")
        st.write(f"- Deepest rep: ~100% (by definition)")
        st.write(f"- Shallow threshold: ~{shallow_threshold / full_depth * 100:.0f}% of best")

        if shallow_rep_indices:
            st.write("Reps that look shallow:", shallow_rep_indices)
        else:
            st.write("No shallow reps detected based on this relative metric.")

        # --------------------------
        # Tempo analysis
        # --------------------------
        st.markdown("**Tempo:**")

        rep_times_sec = np.array(rep_indices) / fps
        if len(rep_times_sec) > 1:
            rep_durations = np.diff(rep_times_sec)
            avg_tempo = float(np.mean(rep_durations))
            tempo_std = float(np.std(rep_durations))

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

        # --------------------------
        # Per-rep debug table
        # --------------------------
        st.markdown("**Per-rep debug info:**")
        rep_times_sec = np.array(rep_indices) / fps
        df = pd.DataFrame({
            "rep": np.arange(1, len(rep_indices) + 1),
            "frame": rep_indices,
            "time_s": rep_times_sec,
            "depth_rel": rep_depths / (full_depth + 1e-6),
        })
        st.dataframe(df)

        # --------------------------
        # Confidence (simple heuristic)
        # --------------------------
        depth_std = float(np.std(rep_depths))
        depth_std_norm = depth_std / (avg_depth + 1e-6)
        consistency = 1.0 - np.clip(depth_std_norm, 0.0, 1.0)

        raw_conf = 0.4 * (avg_depth / (full_depth + 1e-6)) + 0.6 * consistency
        confidence = float(np.clip(raw_conf, 0.0, 1.0))

        st.markdown("**Overall Confidence (rough):**")
        st.write(f"- Estimated confidence: {confidence * 100:.0f}%")

    else:
        st.info("Reps not detected. Try tuning the sliders or using another video.")
        
    # --------------------------
    # BlazePose skeleton preview
    # --------------------------
    st.subheader("Pose skeleton (BlazePose landmarks)")

    # Pick a frame to visualize: middle rep bottom if available, otherwise middle of video
    if len(rep_indices) > 0:
        frame_idx = int(rep_indices[len(rep_indices) // 2])
    else:
        frame_idx = landmarks.shape[0] // 2

    frame_landmarks = landmarks[frame_idx]  # shape (33*3,)
    fig_skel = plot_skeleton_from_landmarks(frame_landmarks)
    st.pyplot(fig_skel)

    st.caption(
        "This is the 33-landmark BlazePose skeleton for one frame "
        "(here we show a frame near the bottom of a squat)."
    )


    # --------------------------
    # Signal plots
    # --------------------------
    st.subheader("Signal Visualization")

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Raw signal
    axs[0].plot(signal)
    axs[0].set_title("Raw hip motion")
    axs[0].set_ylabel("Signal")

    # Normalized + thresholds + markers
    axs[1].plot(norm_signal, label="normalized")
    axs[1].axhline(depth_thresh, linestyle="--", label=f"threshold={depth_thresh:.2f}")

    if len(rep_indices) > 0:
        axs[1].scatter(rep_indices, norm_signal[rep_indices], marker="o", label="rep markers")

    axs[1].set_title(f"Detected reps: {reps}")
    axs[1].set_xlabel("Frame")
    axs[1].set_ylabel("Normalized")
    axs[1].legend()

    plt.tight_layout()
    st.pyplot(fig)

else:
    st.info("Upload a squat video to test.")
