# pulls pose landmarks out of a video file using mediapipe
#
# has three "speed knobs" i added after the first version was painfully slow:
#   - frame_stride: skip every Nth frame. squats span like 30 frames so we
#     don't need every single one for accurate counting
#   - model_complexity: 0 (fast/lite) vs 1 (medium) vs 2 (heavy)
#   - resize_width: shrink frames before feeding to mediapipe
# fast mode with stride=3, lite model, and 480p is like 8x faster than the
# default. accuracy stays basically the same for rep counting.

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose


def extract_pose_from_video(
    video_path,
    model_complexity=0,
    frame_stride=2,
    resize_width=480,
    progress_callback=None,
):
    cap = cv2.VideoCapture(video_path)
    original_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    all_landmarks = []
    frame_idx = 0
    last_progress_emit = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # skip frames per stride
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        # resize down if the video is bigger than we need
        if resize_width and frame.shape[1] > resize_width:
            ratio = resize_width / float(frame.shape[1])
            new_h = int(frame.shape[0] * ratio)
            frame = cv2.resize(frame, (resize_width, new_h))

        # mediapipe wants RGB not BGR (opencv default is bgr - annoying)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            coords = []
            for lm in results.pose_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            all_landmarks.append(coords)
        else:
            # no pose found this frame - fill with NaN, we'll interpolate later
            all_landmarks.append([np.nan] * (33 * 3))

        # only fire the progress callback every ~1% to avoid slowing down the UI
        if progress_callback and total_frames > 0:
            pct_bucket = int(100 * frame_idx / total_frames)
            if pct_bucket != last_progress_emit:
                progress_callback(frame_idx, total_frames)
                last_progress_emit = pct_bucket

        frame_idx += 1

    cap.release()
    pose.close()

    # final progress bump to 100%
    if progress_callback and total_frames > 0:
        progress_callback(total_frames, total_frames)

    landmarks_array = np.array(all_landmarks)
    # important: the effective fps is the original divided by stride,
    # otherwise rep_counter's timing math will be off
    effective_fps = original_fps / float(frame_stride)
    return landmarks_array, effective_fps
