import numpy as np

def count_squats_from_signal(
    signal: np.ndarray,
    fps: float,
    min_squat_seconds: float = 0.7,
    depth_percentile: float = 60.0,
):
    """
    Count squats by:
    1) normalizing & smoothing the signal
    2) finding local minima (squat bottoms)
    3) clustering nearby minima (one cluster per squat)
    4) taking the deepest minimum in each cluster

    Tunable params:
      - min_squat_seconds: min time between squats (affects cluster size)
      - depth_percentile: percentile of minima depth to accept as "real" squats
    """

    # 1) normalize to 0–1
    s = (signal - np.min(signal)) / (np.max(signal) - np.min(signal) + 1e-8)

    # extra smoothing
    window = 11
    kernel = np.ones(window) / window
    s = np.convolve(s, kernel, mode="same")

    # 2) local minima (derivative: negative -> positive)
    ds = np.diff(s)
    candidate_minima = []
    for i in range(1, len(s) - 1):
        if ds[i - 1] < 0 and ds[i] > 0:
            candidate_minima.append(i)
    candidate_minima = np.array(candidate_minima, dtype=int)

    if len(candidate_minima) == 0:
        return 0, s, 0.0, []

    minima_values = s[candidate_minima]
    depth_thresh = np.percentile(minima_values, depth_percentile)
    print(
        f"[DEBUG] #candidate_minima={len(candidate_minima)}, "
        f"depth_percentile={depth_percentile}, depth_thresh={depth_thresh:.3f}"
    )

    # 3) cluster minima by time
    min_gap_frames = int(fps * min_squat_seconds)
    print(f"[DEBUG] min_squat_seconds={min_squat_seconds}, min_gap_frames={min_gap_frames}")

    rep_indices = []
    cluster = [candidate_minima[0]]

    for idx in candidate_minima[1:]:
        if idx - cluster[-1] <= min_gap_frames:
            # same squat cluster
            cluster.append(idx)
        else:
            # close previous cluster
            best_idx = min(cluster, key=lambda j: s[j])
            if s[best_idx] < depth_thresh:
                rep_indices.append(best_idx)
            cluster = [idx]

    # last cluster
    if cluster:
        best_idx = min(cluster, key=lambda j: s[j])
        if s[best_idx] < depth_thresh:
            rep_indices.append(best_idx)

    reps = len(rep_indices)
    return reps, s, depth_thresh, rep_indices
