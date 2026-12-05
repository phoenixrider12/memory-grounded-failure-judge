# Feature bank (format v2)

Precomputed per-window features, labels and annotations of one robot-failure dataset, so that every score can be
computed without videos or GPUs. Built by `scripts/01_extract_features.py export`; read with
`memjudge.data.bank.load_bank`, or set `FEATURE_ROOT=<folder holding the dataset folders>` and every script loads its
episodes from there. `meta.json` names the dataset, its source and license.

## Windows

Every feature describes a causal window `(t - L, t]`; window ends `t` are every `stride` seconds from `first_end`
(`meta.json` `window`; ViFailback / AgiBot / BotFails: 2 s every 0.5 s from 1 s; RoboVAD: 1 s every 0.25 s from
0.5 s). Windows near the start are shorter. Label `y = 1` while the window end lies in a failure span (ViFailback:
from the avoid keyframe to the end of the episode). `window_id` is a global row number shared by all per-window files.

## Files

| File | Rows | Columns |
|---|---|---|
| `episodes.parquet` | episode | `episode` (id), `task`, `success`, `fps`, `num_frames`, `duration_s`, `order` (recording order within the task), `failure_type`, `avoid_frame` / `correct_frame` (episode-level onset and correctable-until frame, when the dataset has them), `fail_start` / `fail_end` (failure spans in frames, end exclusive), `explicit_spans`, `events` (JSON: dataset annotations, see below), `fold` (recording-block fold 0-3), `window_start` (first `window_id`), `n_windows` |
| `windows.parquet` | window | `window_id`, `episode`, `pos` (index within episode), `t_s` (window end), `start_frame`, `end_frame` (inclusive), `y`, `ttf_s` (seconds to the next failure onset; <= 0 inside a span; null if none follows) |
| `features/vjepa2.parquet` | window | `window_id` + one float16[1024] column per camera (`meta.json` `cameras`). V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`) on 16 frames evenly spaced in the window, 256x256, mean of output tokens. Raw (no centering / whitening): fit normalization on your memory set |
| `proprio_windows.parquet` | window | `window_id` + named float32 window features (`meta.json` `proprio_windows`): `pose.*` (at window end), `vel.*` (window mean), `effort.*`, `delta.*` (end - start), `track.*` (\|commanded - measured\|), `wrench.*` (AgiBot). For reference only: the code recomputes them from `frames.parquet` (in the published BotFails and RoboVAD banks the `vel.*` columns used a central difference; the code uses a causal one) |
| `frames.parquet` | (episode, frame) | `episode`, `frame` and one float32 array column per signal (`meta.json` `signals` gives the widths; zero-width signals are absent and recreated as empty arrays) |
| `meta.json` | | dataset, source (name, url, license), window grid, cameras, encoders, signals, proprio column names, fold settings, named task sets (ViFailback `dev` / `heldout` / `eval`) |

## `events` per dataset

- **ViFailback**: spans come from `avoid_frame` (to the end of the episode); `correct_frame` is the annotated last
  correctable frame.
- **AgiBot**: `errors` (start, end, raw `cause`, normalized `reason` such as "empty grip", `restorable`, `comment`,
  `subtask`), `subtasks` ([start, end, "skill: instruction"]), `disturbances`, `takeovers`, `ignore` (intervals where
  alarms are neither right nor wrong; also left out of memory with `skip_ignored`), `instruction`, `source`
  (Rollout / HG-DAgger / Industry chunk), `chunk`.
- **BotFails**: `split` (train = nominal demonstrations, test), `type_group` (anomaly-type range of the test
  episode), `instruction`, `local_index`; `failure_type` is the anomaly type; `correct_frame` = onset + 2.5 s.
- **RoboVAD**: `name`, `split` (official train / validation / test), `errors` (start, end, `reason` = anomaly type,
  severity, visibility); the published bank also holds `eval` (the official evaluation segments, unused here).

## Folds

`fold` is `splits.block_folds(k=4, block=10, buffer=3, seed=0)`: per task, episodes sorted by `order` are cut into
blocks of 10 consecutive recordings, dealt to 4 folds; evaluating fold `f` uses the same task's episodes from other
folds as memory, minus any within 3 recordings of a fold-`f` episode. The BotFails and RoboVAD protocols
(`splits.type_folds`, `robovad.experience_folds`, `robovad.type_folds`) are rebuilt from `events`.

## Loading

```python
from memjudge.data.bank import load_bank

bank = load_bank("features/agibot")                    # tasks=[...] to load less
X = bank.features["vjepa2"]                            # (n_windows, n_cameras, 1024); row i = bank.windows.iloc[i]
episodes = bank.task_episodes()                        # TaskEpisode objects, as the raw loaders return them
```

BotFails and RoboVAD record no joint velocities: `frames.parquet` of the published banks holds velocities derived
with a central difference, and `task_episodes()` recomputes them with a causal (backward) difference.
