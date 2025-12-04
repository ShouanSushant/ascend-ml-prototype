from pose_extraction import extract_pose_from_video
from squat_signal import extract_hip_signal
from rep_counter import count_squats_from_signal
import matplotlib.pyplot as plt
import numpy as np
import os

VIDEO_PATH = r"C:\Users\SHOUAN\Videos\Squat5.mp4"


def main():
    print("=== ASCEND SQUAT AI DEMO ===")
    print("Using video path:", VIDEO_PATH)

    if not os.path.exists(VIDEO_PATH):
        print("ERROR: Video file does NOT exist at this path!")
        return

    print("1) Extracting pose landmarks...")
    landmarks, fps = extract_pose_from_video(VIDEO_PATH)
    print("   → Frames extracted:", landmarks.shape[0], "| FPS:", fps)

    if landmarks.shape[0] == 0:
        print("ERROR: No frames read from the video (landmarks array is empty).")
        return

    print("2) Building squat motion signal...")
    signal = extract_hip_signal(landmarks)
    print("   → Signal length:", len(signal))

    print("3) Counting reps using clustered minima...")
    detected_reps, norm_signal, depth_thresh, rep_indices = count_squats_from_signal(
    signal,
    fps,
    min_squat_seconds=0.85,     # was 0.7
    depth_percentile=72.0,     # was 60.0
    )

    print("   → Detected reps:", detected_reps)

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Top: raw signal
    axs[0].plot(signal)
    axs[0].set_title("Raw squat motion signal")
    axs[0].set_ylabel("Signal")

    # Bottom: normalized signal + threshold + rep markers
    axs[1].plot(norm_signal, label="normalized signal")
    axs[1].axhline(depth_thresh, linestyle="--", label=f"depth_thresh={depth_thresh:.2f}")
    if len(rep_indices) > 0:
        axs[1].scatter(rep_indices, norm_signal[rep_indices], marker="o", label="detected reps")
    axs[1].set_title(f"Normalized signal + detected reps | Detected reps: {detected_reps}")
    axs[1].set_xlabel("Frame")
    axs[1].set_ylabel("Normalized")
    axs[1].legend()

    plt.tight_layout()
    plt.show()

    print("Done. Plot window should be visible now.")


if __name__ == "__main__":
    print("main_demo.py started, calling main()...")
    main()
