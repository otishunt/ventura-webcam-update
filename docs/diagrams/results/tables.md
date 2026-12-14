# Tables

The same tables as the images, for copying into slides or the report.

## The three models

What each one reads and learns

|  | M0 rules | M1 GRU | M2 ViT |
|---|---|---|---|
| Input | landmarks | landmarks | image crop |
| Looks at | 1 frame | 1 second | 1 frame |
| Learns | thresholds only | all weights | fine-tunes DINOv2-S |
| Synthetic edits | no | no | yes |
| Trained on | Mac | Mac and Delta | Delta GPU |
| Live speed | not used live | about 15 fps | about 10 fps (3 models) |

## Training settings

Used in every fold

|  | M1 GRU | M2 ViT |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | 0.001 | 0.00002 backbone, 0.001 head |
| Epochs (at most) | 40 | 10 |
| Early stopping | after 8 without gain | after 3 without gain |
| Batch size | 256 | 64 |
| Dropout | 0.3 | 0.1 |
| Validation | 15% of training clips | 15% of training clips |
| Augmentation | flip, noise, speed, dropped parts | flip, zoom, shift, color, gray |

## Main results

Tested on people the model never saw, 4 people, mean ± sd of 3 seeds

| Model | Clip F1 | Clips detected | False triggers/min | Mirrored clip F1 |
|---|---|---|---|---|
| M0 rules* | 0.356 | 0.323 | 10.5 | 0.356 |
| M1 GRU | 0.804 ± 0.003 | 0.801 | 3.03 ± 0.75 | 0.802 |
| M1 + near-miss negatives | 0.770 ± 0.009 | 0.758 | 1.92 ± 0.63 | 0.783 |
| M2 real data only | 0.723 ± 0.020 | 0.671 | 0.91 ± 0.26 | 0.747 |
| M2 + unedited copies (control) | 0.716 ± 0.038 | 0.660 | 1.10 ± 0.53 | 0.725 |
| M2 + synthetic edits | 0.754 ± 0.032 | 0.700 | 0.97 ± 0.07 | 0.774 |
| M2 + background swap | 0.724 ± 0.008 | 0.669 | 0.69 ± 0.15 | 0.723 |
| M2 + edits + swap (demo) | 0.739 ± 0.004 | 0.685 | 0.48 ± 0.16 | 0.726 |

All rows: meme shown after 14 frames at 0.8 confidence. The demo uses 0.7. * M0 has no seeds: mean of the 4 test people.

## F1 for each meme

Frame F1, mean of 3 seeds; within 0.02 counts as a tie

| Class | M1 GRU | M2 + edits | Better |
|---|---|---|---|
| timeout | 0.82 | 0.95 | M2 |
| pure cinema | 0.94 | 0.93 | tie |
| no meme | 0.92 | 0.93 | tie |
| hands on head | 0.93 | 0.93 | tie |
| arms raised | 0.88 | 0.92 | M2 |
| point sideways | 0.65 | 0.89 | M2 |
| pinch grin | 0.86 | 0.85 | tie |
| point at self | 0.73 | 0.82 | M2 |
| shrek side eye | 0.83 | 0.77 | M1 |
| holding laugh | 0.75 | 0.65 | M1 |
| confused tilt | 0.43 | 0.61 | M2 |
| sleepy squint | 0.28 | 0.24 | M1 |

## Our recordings

Clips scored, by test person

|  | Meme clips | Look-alike clips | Free behavior | Total |
|---|---|---|---|---|
| Person 1 | 129 | 36 | 4 | 169 |
| Person 2 | 143 | 38 | 4 | 185 |
| Person 3 | 99 | 27 | 3 | 129 |
| Person 4 | 132 | 36 | 4 | 172 |
| All | 503 | 137 | 15 | 655 |

663 clips were recorded; 655 are used for testing.

## Synthetic batches

FLUX.2 klein edits that passed the label check

| Batch | Edits | Accepted | Rate | What changed |
|---|---|---|---|---|
| Batch 1 | 4,234 | 2,473 | 58% | 2 variants per source frame |
| Batch 1b | 5,673 | 3,081 | 54% | fixed checks, retried rejects |
| Batch 2 | 14,788 | 8,317 | 56% | more frames, aimed at weak memes |

Batch 1b trains the final model.

## Image editors compared

Same 96 edits on both

|  | FLUX.2 klein | Qwen-Image-Edit |
|---|---|---|
| Edits accepted | 47.9% | 41.7% |
| Time per edit (median) | 2.2 s | 23.8 s |
| GPU | A40 | H200 |
| Team liked the look more |  | yes |

klein gives about 10 times the accepted edits per GPU-hour.

## Lower threshold: more memes, more mistakes

M2 + edits + background swap, 14 frames, mean ± sd of 3 seeds (rerun)

| Threshold | Clip F1 | Mirrored clip F1 | False triggers/min |
|---|---|---|---|
| 0.8 | 0.726 ± 0.042 | 0.739 ± 0.049 | 0.91 |
| 0.7 (demo) | 0.769 ± 0.027 | 0.777 ± 0.046 | 1.24 |

A rerun of the demo model, so 0.8 differs from the main results table.
