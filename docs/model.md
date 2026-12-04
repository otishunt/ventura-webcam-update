# Models

What each model name (M0, M1, M1 aug, M2, …) and run name means, where the code lives,
and how far each one has got. The design rationale is in `README.md` (§3 Models, §6 Experiments);
the commands are in `docs/RUNBOOK.md`.

Every model outputs per-frame class probabilities over the memes in `configs/pipeline.yaml`
`classes` plus `no_meme`. All of them go through the same **hysteresis smoother**
(`memepose/smoothing.py`, `smoother:` in the config): a meme is shown only after it is the
confident top class for `on_frames` frames in a row (0.8 for 14 frames, about 0.47 s) and hidden
after confidence stays below 0.6 for 3 frames. All of them are scored the same way: person-level
splits only (`--split lopo | newcond | newperson | loso`), with frame macro-F1, clip macro-F1,
false triggers per minute on free-behavior clips, and delay until a meme is shown.

## Overview

| name | input | what it is | code | runs on | run names |
|---|---|---|---|---|---|
| **M0** | landmarks, per frame | hand-written rules, thresholds fitted per fold | `memepose/models/rules.py` | Mac | `m0_lopo`, `m0_lopo_v2` |
| **M1 noaug** | 1 s of landmark features | GRU, real data only | `memepose/models/temporal.py` | Mac | `m1_lopo_noaug` |
| **M1 aug** | 1 s of landmark features | same GRU, plus classic feature-space augmentation | `memepose/models/temporal.py` | Mac | `m1_lopo_aug`, `abl_*_s{0,1,2}` |
| **M2** | face and upper-body crop, per frame | pretrained image backbone, fine-tuned | `memepose/models/frame.py` | Delta GPU | `m2_<backbone>_<split>_s<seed>` |
| **M2 syn / ctl** | crops + synthetic edits | M2 with accepted synthetic frames, or the matched control | `memepose/models/frame.py` | Delta GPU | `m2_..._syn_b1b_4p_*`, `m2_..._ctl_b1b_4p_*` (results in RESULTS.md) |
| M3 | landmarks + crops | M1 and M2 combined (stretch goal) | — | — | not built |

## M0: rules

The floor every learned model has to beat. Each meme has one interpretable score built from
MediaPipe blendshapes and keypoints: fist closure, wrist height, finger extension, eyelid
closure, head roll, mouth shape and so on (`rule_scores()` in `rules.py`). On each training fold,
every class gets the threshold that maximizes its one-vs-rest F1. At test time the meme with the
largest normalized margin above its threshold wins. If no meme clears its threshold, the frame is
`no_meme`. There is no training beyond picking those thresholds.

`m0_lopo_v2` is the same idea with revised rules. Its frame macro-F1 is about the same as v1's
(0.32 vs 0.35), but it triggers far more often on free behavior (33 vs 12 false triggers/min).

## M1: landmark temporal model

- **Input:** windows of 30 frames (about 1 s at 30 fps) of about 280 normalized landmark
  features: face blendshapes, pose and both hands, independent of camera distance and framing.
  Each window predicts the class of its **last** frame, so the model is causal and can run live.
- **Architecture:** a linear input projection, then a 2-layer one-directional GRU (hidden size
  128, dropout 0.3). The last time step and the mean over the window are concatenated and passed
  to an MLP head (`GRUNet`). A dilated causal TCN (`TCNNet`) is the alternative: `m1.arch: tcn`.
- **Training:** AdamW for up to 40 epochs, early stopping on a validation set made of 15% of the
  training clips (grouped by clip), class weights `(1/freq)^0.5`.

### M1 noaug vs M1 aug

They differ only in `m1.augment`:

- **M1 noaug** (`--set m1.augment=none`): real windows only.
- **M1 aug** (`m1.augment: classic`, the default): feature-space augmentation applied to each
  training window:
  - `noise_std 0.03`: Gaussian noise, in standardized units
  - `time_scale [0.8, 1.25]`: speed jitter, a stand-in for frame-rate differences
  - `feature_dropout_p 0.1`: zero a whole hand or face block, as when MediaPipe loses a hand
  - `flip_p`: mirror flip as a fixed feature permutation. **Now 0.0**, because of the ablation
    below.

`scripts/run_mac.sh` trains both of them, plus M0, on every Mac run.

### M1 near-miss windows (`m1.aug.nearmiss_p`)

Synthetic negatives made in feature space: a training window of a meme is replaced, with
probability `nearmiss_p`, by a point only 15–40% of the way (`nearmiss_alpha`) from the same
clip's no_meme frames toward the meme (a slight tilt, a half squint, a hand half raised) and
labelled no_meme. The aim is fewer false triggers on look-alike motions. Run on Delta with
`slurm/m1.slurm` (`TAG=nm_4p` against `TAG=aug_4p`). Hand blocks are interpolated as they are,
so a hand missing in the neutral frames comes out with a fractional `present` flag.

### M1 augmentation ablation (`abl_<variant>_s<seed>`)

`python -m memepose.ablate` runs LOPO for each variant with seeds 0, 1 and 2, all with flip on
as the starting point (`full`), then removes one augmentation at a time. Results in
`runs/ablation_summary.md`:

| variant | what changes | frame macro-F1 (mean ± sd over 3 seeds) |
|---|---|---|
| `none` | no augmentation | 0.719 ± 0.006 |
| `full` | all four, flip included | 0.664 ± 0.031 |
| `no_flip` | full minus flip | **0.739 ± 0.019** |
| `no_noise` | full minus noise | 0.711 ± 0.029 |
| `no_timescale` | full minus time-scale | 0.678 ± 0.041 |
| `no_dropout` | full minus feature dropout | 0.649 ± 0.011 |

On the plain test clips, the flip in feature space was what hurt: `shrek_side_eye` F1 fell
from 0.77 to 0.38. That is why `flip_p` is now 0, so the current "M1 aug" is effectively
`no_flip`. With flip off, the other three augmentations help a little (0.739 vs 0.719 for
`none`).

**Caveat:** every meme must also work mirrored (see "Objective" in `CLAUDE.md`), but the test
clips show each meme only the way it was recorded. This ablation could only show flip's cost,
never its benefit. Rerun it with the mirrored test pass (`mirror_*` metrics, on by default
since 2026-11-18) before treating `flip_p: 0` as settled.

**Rerun, 2026-11-18 (`runs/m1m_*`, LOPO):** without flip, the mirrored frame F1 fell to
0.54–0.56, against 0.72 plain, and `shrek_side_eye` scored 0.00 mirrored. With flip
(`flip_p 0.5`), the mirrored F1 was 0.70–0.74, the same as plain, and plain F1 was no worse
than without flip. **M1's `flip_p` is back to 0.5.**

## M2: frame model on crops

- **Input:** one 224 × 224 face and upper-body crop per frame. Crops are exported on the Mac
  (`memepose.generate.frames`) from every 3rd labelled frame and copied to Delta. They stay
  in memory at 256 px.
- **Backbones** (`m2.backbone`):
  - `dinov2_s`: `facebook/dinov2-small`, ViT-S/14, 22M parameters, self-supervised. The main
    model. Features are the CLS token concatenated with the mean of the patch tokens.
  - `efficientnet_b0`: `google/efficientnet-b0`, a 5M-parameter CNN, the speed baseline.
  - `tiny`: a small randomly initialized CNN, only for tests and smoke runs.
  - The head is LayerNorm → dropout → linear.
- **Training:** 10 epochs, 1 warm-up epoch, separate learning rates for the backbone (2e-5) and
  the head (1e-3), weight decay 0.05, label smoothing 0.1, early stopping (patience 3) on 15% of
  training clips, class weights `(1/freq)^0.5`.
- **Augmentation** (on the GPU): random scale and shift of the crop window, a horizontal flip
  (`flip_p 0.5`; a real pixel mirror, unlike M1's feature permutation), color jitter and a little
  grayscale.
- **Evaluation:** each crop's prediction is held forward to the following frames (causal: frame
  *t* uses the latest crop at or before *t*), so M2 goes through the same smoother and clip
  metrics as M0 and M1.
- **Run on Delta:** `sbatch slurm/m2.slurm` (DINOv2, LOPO, seeds 0 1 2), or
  `--export=ALL,BACKBONE=efficientnet_b0`. Run names are `m2_<backbone>_<split>_s<seed>`, plus a
  `TAG` when one is set.

### M2 experiment arms

The comparison that decides whether synthetic data is worth anything is **syn against ctl**,
not syn against real only. See "Objective" in `CLAUDE.md`: the goal is a model that works
live on unseen people and conditions, and generation is tuned for accepted, diverse edits
per GPU-hour.

All arms run with `m2.equal_steps: true`: steps per epoch = real training crops / batch size,
so adding synthetic data changes *what* the model sees, not *how much* training it gets.

| arm | how to submit | what it tests |
|---|---|---|
| real + classic aug | `sbatch slurm/m2.slurm` | baseline (done) |
| **syn** | `TAG=syn`, `--synthetic-images .../synthetic/main/synthetic_frames.csv` | does adding accepted synthetic edits help? |
| **ctl** | `TAG=ctl`, `--synthetic-control --synthetic-images ...` | control arm: the same source frames as `syn`, unedited, so any gain from `syn` can't be explained by simply having more copies of those frames |
| noflip | `TAG=noflip`, `--set m2.aug.flip_p=0` | does the pixel flip hurt one-sided memes the way M1's flip did? **No** (see results): flip stays on |
| **bg** | `TAG=bg_4p`, `--set m2.aug.bg_p=0.5` | background swap: the person's pixels are kept, the room behind them is replaced by a random indoor scene (Places365). Label-preserving by construction, no GPU generation. Compare against the same arm without it (`4p`, `syn_b1b_4p`, `ctl_b1b_4p`) |
| newcond | `SPLIT=newcond` | held-out sessions in new rooms, lighting and outfits (needs `split.heldout_sessions` set) |

A fold never trains on the test person's real frames **or their synthetic variants**: synthetic
frames follow their source clip.

## Results so far (LOPO)

**The current results, decisions, shortcomings and next steps are in [RESULTS.md](RESULTS.md)**
(4 people, 3 seeds, updated 2026-12-04). In brief:

| model | run | clip macro-F1 | false triggers/min | mirror clip F1 |
|---|---|---|---|---|
| M0 rules | `m0_lopo_v2` | 0.330 ± 0.082 | 32.5 | |
| M1 aug | `m1_lopo_aug_4p` | **0.804 ± 0.003** | 3.03 | 0.802 |
| M1 near-miss | `m1_lopo_nm_4p` | 0.770 ± 0.009 | 1.92 | 0.783 |
| M2 real | `m2_dinov2_s_lopo_4p` | 0.723 ± 0.020 | 0.91 | 0.747 |
| M2 control (batch1b) | `m2_dinov2_s_lopo_ctl_b1b_4p` | 0.716 ± 0.038 | 1.10 | 0.725 |
| **M2 synthetic (batch1b)** | `m2_dinov2_s_lopo_syn_b1b_4p` | **0.754 ± 0.032** | 0.97 | **0.774** |
| M2 synthetic + bg swap | `m2_dinov2_s_lopo_syn_b1b_bg_4p` | 0.739 ± 0.004 | **0.48** | 0.726 |

Source: the "Pooled over seeds" table in `/work/hdd/bjeg/meme-pose/runs/comparison.md` (Delta).
- M1 has the best clip F1, but M2 has a third of its false triggers, so the live demo uses
  M2 `syn_b1b`.
- batch1b synthetic edits beat their control by about one sd; batch1 and batch2 did not.
- The pixel flip stays on: without it, mirrored clip F1 drops from 0.71 to 0.49 (3 people).
- Older results (3 people, Nov 15–22) were measured with a different set of people and folds,
  so don't compare them with the table above; see RESULTS.md §4.
