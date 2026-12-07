# Results

Current results, decisions, shortcomings and next steps, as of **2026-12-04**. Written so a
reader (or a new Claude session making slides) needs nothing else. Model and run names are
explained in [model.md](model.md), the system in the [README](../README.md), the commands in
the [RUNBOOK](RUNBOOK.md).

> **For slides:** use numbers, charts and diagrams only. No photos, video frames, crops or
> synthetic images of any team member: the consent form forbids sending them anywhere (see
> `CLAUDE.md`). Meme reference images in the repo are fine.

## 1. The project in brief

- **Task:** a live webcam system recognizes which of 11 memes a person is imitating (plus
  `no_meme`) and shows that meme's image. Classes: arms_raised, point_at_self, sleepy_squint,
  pinch_grin, timeout, hands_on_head, shrek_side_eye, holding_laugh, confused_tilt,
  point_sideways, pure_cinema, no_meme.
- **Data:** our own recordings only: 4 people, 663 clips (each session is 43 short cued clips
  plus a 60 s "act normally" free-behavior clip). Kevin's person (`KFENG147-P001`) was added on
  2026-11-30 and confirms the recipe as the 4th fold rather than shaping it.
- **Research question:** does *generative domain randomization*, which means image edits of our
  own frames that change skin tone, age, hair, clothing, background and lighting while keeping
  the pose, make a model that works better on people it has never seen?
- **Models:**
  - M0: hand-written rules on MediaPipe landmarks
  - M1: a GRU on 1 s of landmark features
  - M2: DINOv2 ViT-S fine-tuned on face and upper-body crops; synthetic images can only feed this one
  - All three go through the same hysteresis smoother: a meme is shown after 14 frames in a
    row with confidence ≥ 0.8.

## 2. How results are judged

- **Person-level evaluation only:** leave-one-person-out (LOPO). Each fold tests one person the
  model never saw, synthetic edits included: an edit follows its source clip.
- **3 seeds per arm**, reported as mean ± sd across seeds. A difference counts only if it is
  larger than about one sd.
- **Synthetic vs control:** every synthetic arm (`syn`) has a control (`ctl`) that uses the
  same source frames *unedited*. Without it, a gain could just come from seeing those frames
  more often.
- **Metrics:**
  - clip macro-F1, the headline number
  - meme clips detected, i.e. clip recall
  - false triggers per minute on free behavior, which is what ruins a live demo
  - mirrored metrics: every meme must work done to either side, but the recordings mostly
    show one side, so the test clips are also scored flipped left-right (`mirror_*`)

## 3. Main results (4 people, LOPO, 3 seeds)

Source: `/work/hdd/bjeg/meme-pose/runs/comparison.md` on Delta, "Pooled over seeds" table.

| arm | what it is | clip F1 | clips detected | false triggers/min | mirror clip F1 |
|---|---|---|---|---|---|
| M1 aug | landmark GRU, classic aug | **0.804 ± .003** | **0.801** | 3.03 ± .75 | **0.802** |
| M1 near-miss | + near-miss no_meme windows | 0.770 ± .009 | 0.758 | 1.92 ± .63 | 0.783 |
| M2 real (`4p`) | DINOv2 crops, real data + classic aug | 0.723 ± .020 | 0.671 | 0.91 ± .26 | 0.747 |
| M2 `ctl_b1b_4p` | + batch1b source frames, unedited | 0.716 ± .038 | 0.660 | 1.10 ± .53 | 0.725 |
| **M2 `syn_b1b_4p`** | + batch1b synthetic edits | **0.754 ± .032** | 0.700 | 0.97 ± .07 | **0.774** |
| M2 `ctl_b1_4p` | + batch1 sources, unedited | 0.732 ± .014 | 0.686 | 0.87 ± .06 | 0.719 |
| M2 `syn_b1_4p` | + batch1 synthetic edits | 0.706 ± .060 | 0.650 | 0.99 ± .19 | 0.689 |
| M2 `bg_4p` | real + background swap | 0.724 ± .008 | 0.669 | 0.69 ± .15 | 0.723 |
| M2 `syn_b1b_bg_4p` | batch1b synthetic + background swap | 0.739 ± .004 | 0.685 | **0.48 ± .16** | 0.726 |
| M2 `ctl_b1b_bg_4p` | batch1b control + background swap | 0.711 ± .025 | 0.662 | 0.87 ± .23 | 0.709 |
| M0 rules (`m0_lopo_v2`) | baseline | 0.330 ± .082 | | 32.5 | |

**Takeaways**

- **Synthetic edits help, but only in their second version (batch1b).** syn_b1b beats its
  control by 0.038 clip F1 (about one sd) and by 0.049 mirrored clip F1, at the same false
  trigger rate. batch1, the first version, did not beat its control with 4 people.
- **M1 (landmarks) has the best clip F1 (0.80), but 3× the false triggers of M2** (3.0 vs
  1.0 per minute). M2 is conservative: it catches about 70% of meme clips but rarely fires
  by mistake.
- **Background swap is the best M2 so far, once the smoother is re-tuned.** At the default
  threshold it halves false triggers (0.97 → 0.48/min) and lowers clip recall, because it
  makes the model less confident. At threshold 0.7 it reaches clip F1 0.780 with 0.93 false
  triggers/min, against 0.754 and 1.02 for syn_b1b (section 6). Mirrored metrics at the new
  threshold are still being checked.
- **Near-miss windows** (M1) cut false triggers by about a third, at the cost of 0.034 clip F1.

### Weak classes (frame F1, mean of 3 seeds, plain test clips)

| class | M2 real | ctl_b1b | syn_b1b | syn_b1b + bg |
|---|---|---|---|---|
| sleepy_squint | 0.22 | 0.19 | 0.24 | **0.33** |
| confused_tilt | 0.59 | 0.50 | **0.61** | 0.60 |
| holding_laugh | 0.61 | 0.62 | **0.65** | 0.55 |
| shrek_side_eye | 0.77 | 0.76 | 0.77 | **0.78** |
| (strong classes: arms_raised, timeout, hands_on_head, pure_cinema, no_meme) | 0.91–0.94 | | | |

`sleepy_squint` is the main failure: about 76% of its true frames are predicted `no_meme`, in
every arm.

## 4. Earlier findings (3 people, before Kevin's data)

| question | arms | result |
|---|---|---|
| Keep the pixel flip? | `mirror` vs `noflip_mirror` | **Yes.** Without it, mirrored clip F1 drops from 0.712 to 0.486 and mirrored clips detected from 0.65 to 0.43. Plain clip F1 also drops slightly (0.693 → 0.675). |
| Do edits beat control? (batch1) | `syn_b1` vs `ctl_b1` | 0.705 ± .012 vs 0.635 ± .074. Against real data only (0.693), the gain is about one sd. |
| Does a bigger, targeted batch help more? (batch2) | `syn_b2` vs `ctl_b2` | **No:** 0.649 vs 0.666. More edits did not mean a better model. |
| How much synthetic data to mix in? | `syn_b2_r025` / `r050` / uncapped | 0.655 / 0.686 / 0.649, all within noise. No ratio rescued batch2. |
| What does classic augmentation add? | `syn_b1b_noaug` vs `syn_b1b` | With 3 people: same clip F1 (0.696 vs 0.690) and fewer false triggers (0.40 vs 0.95). With 4 people, turning it off clearly hurts: `syn_b1b_noaug_4p` 0.688 ± .032 vs 0.754, mirrored 0.685 vs 0.774, false triggers 1.10 vs 0.97. **Classic aug stays on.** |
| Stronger class weighting? | `syn_b1b_cw1` | 0.679 vs 0.690: no help for the weak classes. |
| Do the holding_laugh edits matter? | `syn_b1b_nolaugh` | Removing them drops clip F1 to 0.658. |

## 5. Synthetic data generation

- **Editor:** FLUX.2 klein-4B (`klein4b`) for the bulk work. Each edit is checked for label
  preservation with MediaPipe: pose, hands, head tilt and expression must stay the same.
  Edits that fail are rejected.
- **Backend comparison on 96 edits (proto3):**
  - klein4b: 47.9% accepted, median 2.2 s/edit on an A40
  - Qwen-Image-Edit: 41.7% accepted, 23.8 s/edit on an H200
  - So klein gives about 10× the accepted edits per GPU-hour. The team found Qwen's images
    nicer looking.

| batch | edits | accepted | what changed |
|---|---|---|---|
| batch1 | 4,234 | 2,473 (58%) | every source frame × 2 variants |
| batch1b | 5,673 | 3,081 (54%) | batch1 rechecked with two fixed checks, plus new-seed retries of rejects |
| batch2 | 14,788 | 8,317 (56%) | new crop export (7 frames per held pose), retries aimed at the weak classes |

- **`shrek_side_eye` can't be edited:** 0–10% accepted on both editors. The editors pull the
  sideways gaze back to the camera, so batch2 skips it.
- **Most common rejections:** key expression changed, head tilt changed, hand lost.

## 6. Open: is the background-swap mirror drop real?

On mirrored test clips, the background swap does *not* lower frame-level accuracy: mirrored
frame F1 is 0.787 vs 0.793, and every class is within noise. The drop appears only at the
clip level, after the fixed smoother (0.8 for 14 frames). The likely cause is that the swapped
model is less confident. Fewer frames then cross the threshold, which explains fewer false
triggers *and* fewer detected clips at once.

- **Smoother tuning** (CPU job 24985932, `memepose.tune_smoother`, all 120 smoother settings
  on the 6 arms' saved plain predictions). Results:
  - **Per-person tuning** (settings picked from the other 3 people) was too noisy to use: it
    often picked worse settings than the default.
  - **One shared setting** for every person and seed (mean of 3 seeds):

  | arm | smoother (threshold / frames) | clip F1 | false triggers/min | clips detected |
  |---|---|---|---|---|
  | syn_b1b | 0.8 / 14 (default) | 0.754 | 1.02 | 0.70 |
  | **syn_b1b + bg swap** | **0.7 / 14** | **0.780** | **0.93** | **0.74** |
  | syn_b1b + bg swap | 0.8 / 14 (default) | 0.739 | 0.51 | 0.69 |

  - **Best clip F1 at matched false-trigger rates**, each arm with its best setting
    (mean ± sd over seeds):
    - ≤ 1.0/min: syn_b1b + bg 0.774 ± .033 vs syn_b1b 0.672 ± .059
    - ≤ 0.75/min: 0.750 vs 0.654
  - The swap helps real-only M2 the same way: 0.738 vs 0.618 at ≤ 1.0/min.
  - **Conclusion:** the background swap makes M2 less confident, not worse. At a lower
    threshold it beats syn_b1b on both clip F1 and false triggers.
  - **Caveat:** the setting was chosen on the same test people it is scored on. That favors
    every arm equally, but the absolute numbers are optimistic.
- **Mirrored check, in progress:** the existing runs saved no mirrored predictions, so the
  mirrored metrics at 0.7/14 are unknown. Reruns that save them:
  - `syn_b1b_bg_4pm` (job 24988690)
  - `syn_b1b_4pm` (job 24988691)
  - then `tune_smoother --mirror` on both.
- **Final model with the background swap:** job 24988689 (`m2_dinov2_s_all_syn_b1b_bg_s*`).
  For the demo, set the smoother to `on_threshold: 0.7`, `off_threshold: 0.5`, but only if
  the mirrored check holds.
- **Code (uncommitted):** `evaluate.py` now saves mirrored predictions (`preds_mirror.npz`)
  and `tune_smoother --mirror` tunes on them, so future runs can be tuned on mirrored clips
  directly.

- **Mirrored check, result (2026-12-07, CPU job 25075180, reruns 24988690/1):** mean ± sd of 3 seeds,
  LOPO 4p, smoother x/14 frames.

  | arm | threshold | clip F1 | mirror clip F1 | false triggers/min | mirror FT/min |
  |---|---|---|---|---|---|
  | syn_b1b | 0.8 | 0.728 ± .054 | 0.750 ± .047 | 0.89 | 0.78 |
  | syn_b1b | 0.7 | 0.772 ± .027 | 0.791 ± .023 | 1.26 | 1.28 |
  | syn_b1b + bg | 0.8 | 0.726 ± .042 | 0.739 ± .049 | 0.91 | 0.86 |
  | syn_b1b + bg | 0.7 | 0.769 ± .027 | 0.777 ± .046 | 1.24 | 1.44 |

  - The mirror drop seen in the earlier runs did not reproduce: in these reruns, mirrored clip F1 is
    at or above plain for both arms, and the two arms are within one sd of each other everywhere.
  - Threshold 0.7 raises clip F1 by about 0.04 for both, at about +0.35 false triggers/min.
  - **Decision:** the demo uses syn_b1b + bg at 0.7/0.5. It is no worse offline, and it was the best
    of the three models tried live on 2026-12-07 (`scripts/demo.sh`, default `vit-bg`).

## 7. Deliverables

- **Final model:** job 24876619 trained M2 with the syn_b1b recipe on all 4 people (655
  clips plus 3,081 synthetic edits), 3 seeds. Output:
  `/work/hdd/bjeg/meme-pose/runs/m2_dinov2_s_all_syn_b1b_s{0,1,2}/fold0/model.pt`.
  - Its expected performance on a new person is the LOPO estimate for `syn_b1b_4p`: clip
    F1 0.754, 0.97 false triggers/min.
  - The demo uses M2 rather than M1: M1 has the higher clip F1, but false triggers matter
    more live.
- **Live demo:** `python -m memepose.demo` on the Mac. Pipeline: MediaPipe → crop →
  DINOv2-S → smoother → meme image. Measured per frame on the Mac: about 12 ms for MediaPipe
  and 11 ms for DINOv2-S on MPS.

## 8. Shortcomings

- **Small, narrow data:** only 4 people. Almost every session used a laptop camera under
  overhead light. The `newcond` evaluation (held-out rooms, lighting, outfits) has not been
  run: `split.heldout_sessions` is empty. Kevin has one session.
- **Uncertainty is underestimated:** sd is across 3 training seeds, not across people. With
  only 4 test people, a gain of about one sd is suggestive, not proven.
- **The synthetic gain is fragile:**
  - Only one of three batches (batch1b) beat its control with 4 people.
  - The biggest batch (batch2) did worse than its control.
  - It is not known why batch1b worked and batch2 did not.
- **Weak classes stay weak:** sleepy_squint (frame F1 about 0.2–0.33) is mostly predicted
  `no_meme`. More edits did not fix it: the crop probably shows too little of the eyes.
- **shrek_side_eye** gets no synthetic data: editors can't preserve the side gaze.
- **One smoother setting for every model:** the threshold was tuned on M1 in November. At a
  fixed threshold, comparisons mix accuracy with confidence calibration (see section 6).
- **The live demo hasn't been tested yet** on a real camera with the trained model, only
  on blank frames for speed. Median delay until a meme shows is about 0.58 s.
- **Label checks are imperfect:** they rely on MediaPipe, which misses hands and can't
  judge gaze. Some accepted edits may still carry the wrong label, and some good ones were
  rejected.
- **Fairness claims are out of reach:** four people can't support claims about skin tone,
  age or gender.
- **Engineering debt:** the latest code (background swap, near-miss, demo, final model) is
  uncommitted on branch `cheap-synthetic`. Delta ran it from a copy synced by rsync.

## 9. Next steps

1. **Finish the background-swap decision:** read the mirrored check (jobs 24988690/1); if it
   holds, ship the bg final model (24988689) with the smoother at 0.7.
2. **Test the demo live** with the final model, on a team member and in a room it hasn't seen.
3. **Run `newcond`:** record one held-out session per person in a new room, lighting and
   camera, list them in `split.heldout_sessions`, and evaluate `syn_b1b` vs `ctl_b1b` there.
4. **Give the model a better view of the face** for sleepy_squint and confused_tilt: a
   separate face crop, or M1's face blendshapes. Then consider M3 (M1 + M2 combined), which
   could pair M1's recall with M2's low false triggers.
5. **Tune the smoother per model** instead of reusing M1's setting.
6. **Find out why batch1b helped and batch2 didn't** before generating more data: compare
   per-class edit counts, diversity and acceptance.
7. **Later ideas, not started:**
   - 3D face-model re-rendering (FLAME/SMIRK) to vary gaze and squint while keeping the label
   - pose-guided video generation for new identities
8. **Commit** the `cheap-synthetic` branch once the background-swap decision is made.
