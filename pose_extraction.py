import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose

def extract_pose_from_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    all_landmarks = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame BGR->RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            coords = []
            for lm in results.pose_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            all_landmarks.append(coords)
        else:
            # if pose not found → fill with NaN
            all_landmarks.append([np.nan] * (33 * 3))

    cap.release()
    pose.close()

    landmarks_array = np.array(all_landmarks)
    return landmarks_array, fps
