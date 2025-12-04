import numpy as np

LEFT_HIP = 23
RIGHT_HIP = 24
NUM_LANDMARKS = 33

def extract_hip_signal(landmarks):
    num_frames = landmarks.shape[0]
    hip_y = []

    for i in range(num_frames):
        frame = landmarks[i]
        if np.any(np.isnan(frame)):
            hip_y.append(np.nan)
            continue

        pts = frame.reshape(NUM_LANDMARKS, 3)
        lh = pts[LEFT_HIP, 1]
        rh = pts[RIGHT_HIP, 1]
        hip_y.append((lh + rh) / 2)

    hip_y = np.array(hip_y)

    # Interpolate missing frames
    if np.any(np.isnan(hip_y)):
        good = ~np.isnan(hip_y)
        hip_y = np.interp(np.arange(len(hip_y)), np.flatnonzero(good), hip_y[good])

    # Smooth signal
    window = 5
    kernel = np.ones(window) / window
    smooth = np.convolve(hip_y, kernel, mode="same")

    # Invert so that DOWN = highest peak
    signal = -smooth
    return signal
