# Ascend refactor — drop-in guide

## What's in this folder

```
ascend_refactor/
  app.py                  REPLACES your existing app.py
  rep_counter.py          REPLACES your existing rep_counter.py (backward-compat)
  form_critique.py        NEW
  exercises/
    __init__.py           NEW (registry)
    base.py               NEW (Exercise + FormRule dataclasses)
    squat.py              NEW (refactor of your old squat_signal.py)
  test_smoke.py           NEW (offline integration test, no video needed)
```

## What stays unchanged in your repo

- `pose_extraction.py`     — works as-is, exercise-agnostic
- `pose_viz.py`            — works as-is
- `main_demo.py`           — still works because of the backward-compat
                             alias in `rep_counter.py`, but see note below
- `requirements.txt`       — no new dependencies
- `squat_signal.py`        — **can be deleted** once you confirm the new
                             pipeline works. Its logic now lives in
                             `exercises/squat.py::extract_signal`.

## Step-by-step

1. Copy the contents of this `ascend_refactor/` folder into the root of
   your repo, overwriting `app.py` and `rep_counter.py`.
2. Make sure the new `exercises/` package is at the repo root (same level
   as `app.py`).
3. Run the smoke test from the repo root: `python test_smoke.py`.
   You should see `ALL SMOKE CHECKS PASSED`.
4. Run the app: `streamlit run app.py`. You should now see an
   **Exercise** and **Difficulty** dropdown above the file uploader.
   Upload your existing squat video — counts should match what you had
   before since the squat signal and rep counter algorithms are
   byte-identical to your originals.
5. Once you're happy, you can delete `squat_signal.py` (or keep it as a
   reference; nothing imports it anymore).

## How to add the next exercise (e.g. pushup)

1. Create `exercises/pushup.py` modeled on `exercises/squat.py`:
   - implement `extract_signal(landmarks)` (probably mean shoulder y,
     inverted so bottom of pushup = lowest value)
   - define `FormRule` objects (e.g. elbow angle, body-line straightness)
   - assemble an `Exercise` instance named `pushup`
2. In `exercises/__init__.py`, add:

   ```python
   from exercises.pushup import pushup
   _EXERCISES = {squat.name: squat, pushup.name: pushup}
   ```
3. That's it. The Streamlit dropdown picks it up automatically and the
   form-critique evaluator works on it with no changes.

## Form-critique design notes

- Rules live as data on each Exercise — no exercise-specific Python in
  the evaluator. To make a rule stricter, just tighten its
  `thresholds_by_difficulty` entry.
- Angles are computed in 2D (x, y only) on purpose. BlazePose `z` is
  noisy on a single monocular camera and would add false positives.
- Only `check_at="bottom"` is wired up right now. `"top"` and `"always"`
  modes are reserved for future exercises where mid-rep angles matter
  (e.g. flagging a pushup that doesn't lock out at the top).

## Caveats / known limitations

- Squat rules currently use the **left** side (left hip / knee / ankle).
  If a video is filmed from the right side, BlazePose will still infer
  both sides but visibility is asymmetric. A future improvement is to
  auto-pick the side with higher landmark confidence per frame.
- The relative-depth/tempo block in `app.py` is generic and still runs
  for every exercise — that's why pushups will also get a "shallow rep
  X% of best" readout when you add them.
- The rep counter's `depth_percentile` filter can drop one perfectly
  uniform rep in a clean set of N reps (this is how the algorithm
  always worked; the refactor doesn't change it).
