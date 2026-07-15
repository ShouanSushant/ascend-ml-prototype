# counts squat/pushup reps from a 1d motion signal (hip y for squats etc.)
#
# my first version used a percentile filter on candidate minima. big mistake -
# on my test video with 12 reps it counted 31 because it treated noise at the
# start/end of the video as reps. rebuilt it around scipy find_peaks with
# prominence which is what actually works.
#
# three layers stacked to reject noise:
#   1) find the "active" chunk of the video (where the workout actually is)
#      by clustering prominent peaks in time. noise = 1-2 isolated peaks.
#      workout = a big cluster of peaks close together.
#   2) normalize using 10th/90th percentile of the active region so a single
#      outlier dip doesn't wreck the scale.
#   3) after peaks are found, trim off first/last if their depth or prominence
#      is way out of line with the rest (catches that one weird dip at the end
#      of the video when you stop recording).

import numpy as np
from scipy.signal import find_peaks


def _longest_cluster(extrema, max_gap_frames):
    # given a sorted list of frame indices, find the largest contiguous group
    # where consecutive items are within max_gap_frames of each other.
    if not extrema:
        return []
    clusters = [[extrema[0]]]
    for e in extrema[1:]:
        if e - clusters[-1][-1] <= max_gap_frames:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    return max(clusters, key=len)


def _find_active_window(signal, fps, max_gap_seconds=3.0, min_extrema=4,
                       prominence_frac_of_iqr=0.3):
    # find where in the video the person is actually working out
    n = len(signal)
    if n < 30:
        return 0, n
    q25 = float(np.percentile(signal, 25))
    q75 = float(np.percentile(signal, 75))
    iqr = q75 - q25
    if iqr < 1e-8:
        return 0, n
    # use IQR to set a prominence floor that adapts to this specific video
    prominence = prominence_frac_of_iqr * iqr
    min_distance = max(1, int(fps * 0.3))
    # peaks going up AND down (reps have both)
    peaks_pos, _ = find_peaks(signal, prominence=prominence, distance=min_distance)
    peaks_neg, _ = find_peaks(-signal, prominence=prominence, distance=min_distance)
    all_extrema = sorted(list(peaks_pos) + list(peaks_neg))
    if len(all_extrema) < min_extrema:
        return 0, n
    max_gap_frames = max(int(fps * max_gap_seconds), 15)
    cluster = _longest_cluster(all_extrema, max_gap_frames)
    if len(cluster) < min_extrema:
        return 0, n
    pad = max_gap_frames // 2  # a bit of buffer on each side
    return max(0, cluster[0] - pad), min(n, cluster[-1] + pad)


def _trim_edge_outliers(rep_indices, prominences, depths,
                        depth_outlier_offset=0.3,
                        prominence_ratio=1.4,
                        max_trim_per_side=2):
    # if the very first or last rep is way more prominent/deeper than the
    # middle ones, it's probably noise (like the end-of-video sit-down dip)
    rep_indices = list(rep_indices)
    prominences = list(prominences)
    depths = list(depths)
    # trim from the left
    for _ in range(max_trim_per_side):
        if len(rep_indices) < 3:
            break
        med_d = float(np.median(depths[1:]))
        med_p = float(np.median(prominences[1:]))
        if (depths[0] < med_d - depth_outlier_offset or
            prominences[0] > prominence_ratio * med_p):
            rep_indices.pop(0); prominences.pop(0); depths.pop(0)
        else:
            break
    # trim from the right
    for _ in range(max_trim_per_side):
        if len(rep_indices) < 3:
            break
        med_d = float(np.median(depths[:-1]))
        med_p = float(np.median(prominences[:-1]))
        if (depths[-1] < med_d - depth_outlier_offset or
            prominences[-1] > prominence_ratio * med_p):
            rep_indices.pop(-1); prominences.pop(-1); depths.pop(-1)
        else:
            break
    return rep_indices, prominences, depths


def count_reps_from_signal(
    signal, fps,
    min_squat_seconds=0.85,
    min_prominence=0.25,
    max_depth_value=0.55,
    auto_active_window=True,
    max_gap_seconds=3.0,
    trim_edge_outliers=True,
    edge_outlier_ratio=1.4,
    edge_depth_offset=0.3,
    # keeping these old param names around so nothing else breaks:
    depth_percentile=None,
    activity_threshold_frac=None,
):
    n = len(signal)

    # step 1: find the workout window
    if auto_active_window:
        start, end = _find_active_window(signal, fps, max_gap_seconds=max_gap_seconds)
    else:
        start, end = 0, n
    if end - start < 30:
        # active window too small - fall back to whole signal
        start, end = 0, n
    active = signal[start:end]

    # step 2: normalize using percentiles (robust to outliers)
    lo = float(np.percentile(active, 10))
    hi = float(np.percentile(active, 90))
    rng = hi - lo
    if rng < 1e-8:
        # edge case - signal is totally flat in active region
        lo = float(np.min(active)); hi = float(np.max(active)); rng = hi - lo + 1e-8
    s_full = (signal - lo) / rng
    s_full = np.clip(s_full, -0.5, 1.5)

    # smooth a bit so tiny wiggles don't count
    window = 11
    kernel = np.ones(window) / window
    s_smooth_full = np.convolve(s_full, kernel, mode="same")

    # step 3: actual peak detection inside the active window
    active_smoothed = s_smooth_full[start:end]
    distance_frames = max(1, int(fps * min_squat_seconds))
    peak_idx, props = find_peaks(-active_smoothed, prominence=min_prominence,
                                  distance=distance_frames)
    proms = props.get("prominences", np.array([]))

    # depth filter - reps have to actually dip low enough
    depth_mask = active_smoothed[peak_idx] <= max_depth_value
    peak_idx = peak_idx[depth_mask]
    proms = proms[depth_mask]
    depths = active_smoothed[peak_idx]

    raw_count = len(peak_idx)

    # step 4: kill outlier reps at the edges
    if trim_edge_outliers and len(peak_idx) >= 3:
        kept_idx, kept_proms, kept_depths = _trim_edge_outliers(
            list(peak_idx), list(proms), list(depths),
            depth_outlier_offset=edge_depth_offset,
            prominence_ratio=edge_outlier_ratio,
        )
        peak_idx = np.array(kept_idx, dtype=int)
        proms = np.array(kept_proms, dtype=float)

    # convert back to original video frame numbers
    rep_indices = [start + int(p) for p in peak_idx]
    trimmed = raw_count - len(rep_indices)

    # debug prints so we can tell what's happening when it goes wrong
    print(f"[DEBUG] active window: frames {start}-{end} of {n} ({(end-start)/max(n,1)*100:.0f}% of video)")
    print(f"[DEBUG] normalization (10/90 pct): lo={lo:.3f}, hi={hi:.3f}, range={rng:.3f}")
    print(f"[DEBUG] find_peaks: raw {raw_count} after depth, trimmed {trimmed} edge outliers, final {len(rep_indices)}")
    return len(rep_indices), s_smooth_full, max_depth_value, rep_indices


# backward compat - old name still works
count_squats_from_signal = count_reps_from_signal
