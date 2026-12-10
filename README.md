# Grounding a Vision-Language Failure Judge in a Robot's Own Experience

Code for the CS224V report of the same title. A robot keeps an **experience memory**: short labeled windows (2 s of
video and proprioception) of its past episodes, each failing or nominal. For every moment to judge it retrieves the
most similar stored failures and the most similar nominal moments. The memory is used in two ways:

- **Memory-grounded VLM judge** (report Sec. 3.4, 4.2). Claude, run as read-only Claude Code subagents, judges a
  case folder holding the current moment and its labeled neighbors from memory, and returns the probability that the
  robot is failing and a likely cause.
- **Contrastive Memory Retrieval (CMR)** (Sec. 3.3, 3.5, 4.3). It scores a moment as its mean similarity to the 10
  nearest stored failure windows minus its mean similarity to the 10 nearest nominal windows. CMR is a training-free
  monitor that runs on every window, and its retrieval selects the judge's context. It is compared with other ways
  of reading the same memory: successes only (nearest nominal, Mahalanobis, RND as in FIPER), failures only, a
  logistic classifier, and CMR + classifier.

Results cover four real-robot datasets (ViFailback, AgiBot World, BotFails, RoboVAD), with 6,663 episodes over 46
tasks. The tables and Figs. 2-3 of the report can be reproduced from a precomputed feature bank and the stored judge
answers, on CPU and without calling a VLM (Tables 2 and 3 over three datasets, since the RoboVAD answers are not
shipped, see "Notes on reproducibility"). Fig. 1 also needs the raw BotFails videos.

**Authors and contact:** Megha Bindiganavale (megha.bindiganavale@stanford.edu) and Aryaman Gupta
(aryamann@stanford.edu), Stanford University.

## Contents

```
memjudge/                 the Python package
  data/                   dataset loaders (vifailback, agibot, botfails, robovad), episodes and window grid,
                          cross-validation folds (splits), feature bank (bank.py, BANK.md)
  features/               V-JEPA 2 video features (video.py) and proprioceptive window features (proprio.py)
  memory.py               embedding phi(x) (Eq. 1), task memory, memory selection under a budget
  scores.py               CMR (Eq. 2) and every other score read from the memory, the classifier, one-class
                          baselines, the CMR + classifier ensemble
  methods.py              the compared methods under one name each, and the cross-validation runner
  eval.py                 detection metrics (failures detected at x false alarms / min, window AUROC, ...)
  summary.py              per-task metrics of saved runs, averaged per dataset
  experiments/            memory editing (store-back, budgets, failure and episode selection)
  vlm/                    judge cases (cases.py), instructions (prompt.md), transcript audit, scoring
  viz.py                  shared figure style
scripts/                  the pipeline, numbered by step (below), and reproduce_all.sh
  figures/                Figs. 1-3 of the report
.claude/                  the judge subagent (agents/failure-judge.md) and the /judge command
results/                  the report's numbers (reference tables) and the stored judge answers (results/vlm)
tests/                    unit tests on synthetic episodes (no data needed)
```

## Installation

Python 3.11. The versions below are those the results were computed with (`requirements.txt`).

```bash
conda env create -f environment.yml        # creates "memjudge" and installs this package (pip install -e .)
conda activate memjudge
python -m pytest                           # 23 tests, a few seconds, no data needed
```

or, in an existing environment: `pip install -r requirements.txt && pip install -e .`

Steps 2-4 and 7 need only the CPU packages. The RND baseline uses PyTorch (and a GPU when one is available, see
"Notes on reproducibility"). Feature extraction (step 1) needs a CUDA GPU with `torch`, `transformers` and `av`
(PyAV). The figures need Ghostscript (`gs`, `pdffonts`) and the Times New Roman font. On Debian or Ubuntu these come
from the packages `ghostscript`, `poppler-utils` and `ttf-mscorefonts-installer`; pass `--font-dir` to use another
folder of `.ttf` files. Step 6 needs [Claude Code](https://docs.claude.com/en/docs/claude-code).

## Data

Each location is set with an environment variable. The defaults are relative to the repository root, so run every
command from there.

| Variable | Default | Contents |
|---|---|---|
| `FEATURE_ROOT` | `features/` | feature bank: `vifailback/ agibot/ botfails/ robovad/` (format: `memjudge/data/BANK.md`) |
| `DATA_ROOT` | `datasets/` | raw datasets, only for steps 1 and 5 and Fig. 1 |
| `OUTPUT_ROOT` | `outputs/` | per-window outputs (`runs/`) and result tables (`tables/`) |
| `FEATURE_CACHE` | `.cache/features/` | per-video features written by step 1 before the bank is exported |

**Feature bank.** Per-window V-JEPA 2 features, labels, annotations and per-frame proprioception of ViFailback,
AgiBot World and BotFails, about 2.3 GB, in the Hugging Face dataset
[`cs224v-datasets/memjudge-features`](https://huggingface.co/datasets/cs224v-datasets/memjudge-features).
`bash scripts/00_download.sh features` downloads it into `features/`.

**RoboVAD features are not shared.** RoboVAD's license (CC BY-NC-ND 4.0) does not allow its data or anything derived
from it, such as these features, to be redistributed, so the bank leaves it out. Its results can be reproduced by
recomputing its features from the raw data: download RoboVAD (`bash scripts/00_download.sh robovad`), then run step 1
for it (`python scripts/01_extract_features.py extract --dataset robovad`, then `... export --dataset robovad`, a
few hours on one GPU), which writes `features/robovad/` in the same format. Without it, steps 2-4 run on the other three
datasets, and the four-dataset means of the report are not formed.

**Raw datasets** (`bash scripts/00_download.sh <name>`). Each dataset keeps its own license. Respect it.

| Dataset | Source | License | Size |
|---|---|---|---|
| ViFailback | [sii-rhos-ai/vifailback-dataset-lerobot](https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot) | see the dataset page | ~28 GB |
| AgiBot World 2026, Theme 3 | [agibot-world/AgiBotWorld2026](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026) (gated) | CC BY-NC-SA 4.0 | ~300 GB of tar chunks for all 10 tasks |
| BotFails | [kantine/BotFails](https://huggingface.co/datasets/kantine/BotFails) | Apache-2.0 | ~9 GB |
| RoboVAD | [Zenodo record 22754659](https://zenodo.org/records/22754659) | CC BY-NC-ND 4.0 | ~7 GB |

**RoboVAD** is licensed CC BY-NC-ND 4.0, so download it yourself from Zenodo and never redistribute it or anything
derived from it (features, images, case folders). This repository contains no RoboVAD data. For the same reason, the
stored judge answers in `results/vlm` leave out the RoboVAD moments (see `results/README.md`).

## Quick start: one task in under a minute

From the feature bank, on CPU. This runs CMR and three baselines on one BotFails task and evaluates them:

```bash
export FEATURE_ROOT=features OUTPUT_ROOT=outputs/quickstart
python scripts/02_run_scores.py --task-sets botfails --tasks domotic_dishTidyUp \
    --methods cmr successes_only failures_only classifier --jobs 4
python scripts/03_evaluate.py --jobs 4
```

`outputs/quickstart/tables/detection_rows.csv` then holds that task's metrics. Its `curve/detected@1.0` (failures
detected at 1 false alarm per minute) should equal the rows of the same task and method in
`results/detection_rows.csv`. For this task these are 0.8 for CMR, 0.7 for successes only, 0.0 for failures only and
0.5 for the classifier.

## The pipeline, step by step

Steps 2-4 and 7 are all that is needed to reproduce every table from the feature bank. `scripts/reproduce_all.sh`
runs them in order and then draws the figures. Runtimes are for one 48-core machine. Most steps parallelize with
`--jobs`.

| Step | Command | Needs | Writes | Time |
|---|---|---|---|---|
| 0 | `bash scripts/00_download.sh features` (and `vifailback`, `botfails`, `robovad`, `agibot all` for raw data) | network | `features/`, `datasets/` | download |
| 1 | `python scripts/01_extract_features.py extract --dataset <d>` then `... export --dataset <d>` | raw data, GPU | `$FEATURE_CACHE`, then the bank in `features/<d>` | hours per dataset on one GPU (needed only for RoboVAD: the other three are in the bank) |
| 2 | `python scripts/02_run_scores.py` | bank | `outputs/runs/main/<task set>/<method>.{windows,episodes}.parquet` | under an hour (about 6 CPU-hours in all) |
| 3 | `python scripts/03_evaluate.py` | step 2 | `outputs/tables/detection_rows.csv`, `detection.csv` | minutes |
| 4 | `python scripts/04_memory_experiments.py run`, then `... summarize` | bank | `outputs/runs/memory/...`, `outputs/tables/memory_*.csv` | the longest step: many hours (the original run was spread over four 48-core machines) |
| 5 | `python scripts/05_vlm_cases.py --out bench` | bank, raw videos | `bench/cases/`, `bench/key.csv` | about 30 min per dataset (only to judge anew) |
| 6 | Claude Code workflow `scripts/06_vlm_judge.workflow.js`, then `python scripts/06_vlm_collect.py` | Claude Code | `bench/answers_<condition>.json` | about 1,440 judge calls (only to judge anew) |
| 7 | `python scripts/07_vlm_score.py` (stored answers) or `--bench bench` (yours) | step 2, `results/vlm` | `outputs/tables/moments_*.csv` | ~30 s |
| 8 | `python scripts/figures/fig{1_overview,2_simplane,3_memory}.py` | steps 2-4 (Fig. 1 also the raw BotFails videos) | `figures/*.pdf`, `*.png` | minutes |

**Step 2** runs each method of `memjudge/methods.py` on each task set under its protocol (report Sec. 4.1). These
are recording-block folds for ViFailback and AgiBot World, type folds with the nominal demonstrations always in
memory for BotFails, and the official training episodes plus recording-block folds for RoboVAD. Each evaluated episode is scored with a memory of the same task built from the other folds. There are six
task sets: `vifailback` (4 development tasks), `vifailback_heldout` (17), `agibot` (5 policy tasks),
`agibot_industry` (5), `botfails` (10) and `robovad` (5). Analysis pools the development and held-out sets of each
dataset. `--task-sets`, `--methods` and `--tasks` restrict a run, for example to one task.

**Step 3** computes, for every saved run and task, the matched curve (`curve/detected@x`, the best detection rate
with at most x false alarms per minute, thresholds swept on the evaluated episodes) and the deployment operating
points (`cal@b/...`, thresholds calibrated on the task's other folds). It then averages them over the tasks of each
dataset and over the four datasets (rows with `dataset == "mean"`).

**Step 4** builds edited memories and saves CMR's outputs for each. The experiments are: store back n examples of a
removed failure type; nominal-window and failure-event budgets; selection rules for failures and for whole episodes;
and seen versus unseen failure types. `summarize` turns the saved outputs into the tables behind Fig. 3.

**Steps 5-7: the VLM judge.** Step 5 samples 120 moments per dataset (40 failing, 20 shortly before a failure, 30
random nominal, 30 nominal at the step where another episode failed) and renders each as a case folder in three
conditions. These are `zeroshot` (no memory), `rag` (the 2 nearest stored failures, the 2 nearest nominal windows and
examples of other failure types, all labeled) and `ragstats` (plus the labels of the 20 nearest stored windows). The
answer key stays outside the case folders. Step 6 runs the judges in Claude Code (next section). Step 7 scores the
judges and the memory scores on the same moments.

### Running the judge with Claude Code

The judge is the subagent `.claude/agents/failure-judge.md`. Its only tool is `Read`, and its system prompt
(report Appendix B, Prompt 2) restricts it to the files named in its message. The instructions sent with every
batch are in `memjudge/vlm/prompt.md`, and step 5 copies them to `bench/cases/INSTRUCTIONS.md`. To judge:

1. Open Claude Code in this repository and type `/judge bench` (`.claude/commands/judge.md`). Or run the workflow
   directly with the Workflow tool:
   `Workflow({scriptPath: "scripts/06_vlm_judge.workflow.js", args: {root: "<absolute path of bench/cases>",
   datasets: ["vifailback", "agibot", "botfails", "robovad"], n: 120}})`.
   It starts one fresh judge per batch: 5 cases with references or 10 without. The first answer for each case is
   final.
2. `python scripts/06_vlm_collect.py --transcripts <the workflow's transcript folder> --cases bench/cases --out bench`
   audits every judge transcript. A judge that calls any tool other than `Read` on a file under `cases/` loses all
   its answers, and the drop is reported. The stored run had no violation in 1,440 judgments by 240 judges.
3. `python scripts/07_vlm_score.py --bench bench` scores the new answers.

Leakage rules: case folders contain only images, the task instruction, the robot state and labeled references. They
contain no episode ids, times or answers. Keep `bench/key.csv` outside `bench/cases/`. If the judges run on another
machine, copy only `cases/` there.

## Where each result of the report comes from

All tables below are written to `$OUTPUT_ROOT/tables`. The same file under `results/` holds the report's numbers.

| Report | Command | Table and rows |
|---|---|---|
| Table 2 (judging 480 moments) | step 7 | `moments_detection.csv` (`subset == "now"`, `dataset == "mean"`): `detected@10%fpr` gives *Detected*, `flags_nominal@p>=0.5` gives *Flags nominal*. `moments_auroc.csv` (`subset == "now"`) gives the AUROC, per dataset and the mean. Rows: *VLM, no memory*, *VLM + neighbors*, *VLM + neighbors + statistics*, *Successes only*, *Binary classifier*, *CMR*, *CMR-VLM* |
| Sec. 4.2, prediction 0.5-2 s ahead | step 7 | `moments_auroc.csv`, `subset == "early"` |
| Table 3 (failure categories) | step 7 | `moments_failure_types.csv`, `moments == "failing now"`. Δ is `judge - CMR AUROC`, and * marks a CI that excludes 0 |
| Table 4 (monitoring) | steps 2-3 | `detection.csv`: `curve/detected@1.0` per dataset and `mean`, and the `mean` row's `curve/window_auroc`. RND is the row `rnd_mean` |
| Fig. 2 (similarity plane) | steps 2-3, then `fig2_simplane.py` | `figures/simplane.pdf` |
| Sec. 4.3 text (2 FA/min, score variants, proprioception, calibrated thresholds) | steps 2-3 | `detection.csv`: `curve/detected@2.0`; rows `vote_k20`, `cmr_max`, `cmr_k5`, `cmr_k20`, `successes_only_max`, `failures_only_max`, `cmr_video_only`, `cmr_pose_proprio`; `cal@1/detected` and `cal@1/false_alarms_per_min` |
| Fig. 3 and Sec. 4.3, H3-H4 (editing the memory) | step 4, then `fig3_memory.py` | `memory_storeback.csv` (a), `memory_storeback_types.csv` (per type), `memory_budget.csv` and `memory_fail_budget.csv` (b), `memory_fail_select.csv` and `memory_fail_select_coverage.csv` (c), `memory_episodes.csv` and `memory_episodes_share_log.csv` (d), `memory_seen_unseen.csv` (seen versus unseen types) |
| Fig. 1 (overview) | steps 2-3, then `fig1_overview.py` | `figures/overview_spill.pdf` |
| Appendices A and B (judge instructions, system prompt, batch message) | | `memjudge/vlm/prompt.md`, `.claude/agents/failure-judge.md`, `scripts/06_vlm_judge.workflow.js` |
| Table 5 (example judgements, Appendix C) | | stored answers in `results/vlm/answers_{zeroshot,ragstats}.json` (cases `botfails_case_0016`, `botfails_case_0005`, `agibot_case_0046`, `vifailback_case_0082`) |

The example rollouts of Figs. 4-6 (Appendix C) come from a separate run of the judge on consecutive moments of three
episodes, which this repository does not include, so no script here produces them.

## Names in the code

| Report | Code (`memjudge/methods.py`) |
|---|---|
| CMR (k = 10) | `cmr`, a `RetrievalConfig("cmr")` |
| Successes only: nearest nominal, Mahalanobis, RND (FIPER) | `successes_only`, `mahalanobis`, `rnd_seed{0,1,2}` (averaged: `rnd_mean`) |
| Failures only: nearest failures | `failures_only` |
| Binary classifier | `classifier` (logistic regression, C = 1) |
| CMR + classifier | `cmr_classifier` (both standardized on held-out memory, then averaged) |
| Score variants | `cmr_k5`, `cmr_k20`, `cmr_max`, `vote_k20`, `successes_only_max`, `failures_only_max` |
| Proprioception ablation | `cmr_video_only`, `cmr_pose_proprio` |
| Judge conditions: no memory, + neighbors, + statistics | `zeroshot`, `rag`, `ragstats` (folder and answer-file names) |

## Notes on reproducibility

- **Causal velocity.** BotFails and RoboVAD record no joint velocities. They are derived from the joint positions
  with a backward difference, v[t] = (s[t] - s[t-1]) * fps, which uses no frame after t. The published feature bank
  stored a central difference, so the bank loader recomputes the velocity on load. All reported scores use the
  backward difference. The stored judge cases were built before this fix, so case folders rebuilt by step 5 differ
  slightly from the judged ones for these two datasets. Rebuilding the BotFails cases gives the same 120 moments,
  case ids and instructions. The robot-state arm speed differs, and in 4 of the 120 cases the retrieved references
  or the retrieval statistics differ slightly, because velocity enters the retrieval embedding.
- **RND** trains small networks on the GPU when one is available, and results differ slightly between GPUs and
  between GPU and CPU (a rerun on other GPUs moved RND's per-dataset detection by up to about 2 points and left the
  report's rounded RND numbers unchanged). Every other score is deterministic. Different CPUs can still change
  scores by about 1e-8 through BLAS.
- **Detected at 10% FPR** (Table 2) breaks ties between equal scores at random, which matters for the judge's
  discrete probabilities. Step 7 computes the expected value of the random tie-break in closed form. The report's
  numbers came from averaging 100 random tie-breaks, so `moments_detection.csv` can differ from `results/` by up to
  about 0.01 (see `results/README.md`). Table 3 still averages 100 random tie-breaks, because the same random
  generator also drives its bootstrap intervals.
- **Without the RoboVAD judge answers** (left out of `results/vlm` because of its license), step 7 averages Table 2
  over three datasets. Table 3 then also differs, because its categories and random draws depend on all moments.
- Internal folder and column names (`curve/detected@1.0`, `cal@1/...`, `rag`, `ragstats`) follow the original runs so
  that every number can be traced back to the saved outputs.

## License

The code and result tables are released under the MIT License (`LICENSE`): use, modify and share them
freely. The datasets, and the feature bank and judge answers derived from them, keep their own licenses (above).
