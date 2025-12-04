import matplotlib.pyplot as plt
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def plot_skeleton_from_landmarks(landmarks_frame):
    """
    landmarks_frame: 1D or 2D array for a single frame.
                     Shape can be (33*3,) or (33, 3).
    Returns a matplotlib figure with the 33-point skeleton.
    """
    arr = np.array(landmarks_frame)

    if arr.ndim == 1:
        pts = arr.reshape(33, 3)   # (33, x/y/z)
    else:
        pts = arr

    xs = pts[:, 0]
    ys = pts[:, 1]

    fig, ax = plt.subplots(figsize=(4, 6))

    # plot landmarks
    ax.scatter(xs, -ys, s=10)  # flip y so up is up

    # plot connections (your version uses raw ints)
    for c in mp_pose.POSE_CONNECTIONS:
        i = c[0]
        j = c[1]
        ax.plot(
            [xs[i], xs[j]],
            [-ys[i], -ys[j]],
            linewidth=1,
        )

    ax.set_title("BlazePose 33-landmark skeleton")
    ax.set_xlabel("x (normalized)")
    ax.set_ylabel("y (normalized)")
    ax.set_aspect("equal")
    ax.grid(True)

    return fig
