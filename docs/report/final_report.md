# Ventura Meme-Pose: Live Meme Recognition from a Webcam

## 1. Introduction

We built a system that recognizes which of 11 internet memes a person is imitating through a laptop webcam and shows that meme on screen in real time. The memes range from large poses, such as both fists raised overhead, to small facial expressions, such as a sleepy squint or a sideways glance. Anything else, including similar everyday movements like stretching or rubbing an eye, should produce no meme.

The task is challenging for three reasons. Several memes differ only in subtle facial cues. The system must stay quiet during normal behavior, because a false trigger is the most visible failure in a live demo. And no dataset exists, so all our data came from the four of us, which lets a model learn our faces and rooms instead of the poses.

We recorded 663 labelled clips and trained two deep models: a recurrent network over body, hand and face landmarks, and a fine-tuned vision transformer over image crops. To help the image model generalize to new people, we edited our own frames with open-weight image editors, changing skin tone, age, hair, clothing, background and lighting while keeping the pose, and tested the edits against a matched control.

## 2. Background

Webcam gesture recognition is commonly built on landmark detectors such as MediaPipe (Lugaresi et al., 2019), and tools like Teachable Machine train small pose classifiers in the browser (Carney et al., 2020). Actions are usually recognized from landmark sequences with graph networks (Yan et al., 2018) or recurrent networks such as the GRU (Cho et al., 2014). Self-supervised image backbones such as DINOv2 (Oquab et al., 2024) fine-tune well from small datasets.

When real data is scarce, synthetic data can add variety. Domain randomization trains on images with random textures and lighting so the real world looks like one more variation (Tobin et al., 2017). Synthetic humans and faces have trained pose and face models (Varol et al., 2017; Wood et al., 2021), and diffusion models have been used to augment image datasets (He et al., 2023; Trabucco et al., 2024). Instruction-based editors change appearance while keeping structure (Brooks et al., 2023), but Seo et al. (2026) found that they shift skin tone and add stereotyped features, which describing observable features in the prompt reduces.

## 3. Data and Methods

**Data.** Our recording app plays 43 prompts per session: each meme three times, 9 look-alike movements, and 60 seconds of normal behavior. Each clip has NOW and RELAX cues that serve as weak labels. Four people recorded 663 clips, 655 of which are used. Under our consent form, recordings never left team-controlled machines, and all editing ran on our own allocation on the NCSA Delta cluster, so this report shows no images of participants.

**Preprocessing.** MediaPipe extracts face points with 52 expression blendshapes, body points and hand points on every frame. We convert them to about 280 features that do not depend on camera distance. Because people react late to cues (median 616 ms), we located each pose's true start and end from landmark motion. For the image model we cut a square crop around the face, arms and hands.

**Models.** All models output per-frame probabilities over 12 classes and share one smoother (Figure 1). M0 is a baseline of hand-written landmark rules with fitted thresholds. M1 is a two-layer GRU over one second of landmark features. M2 is a DINOv2 ViT-S/14 vision transformer fine-tuned on 224-pixel crops. Both learned models use flip, noise or color augmentation. The smoother shows a meme only after it has been the top class with probability of at least 0.8 for 14 frames, about half a second.

![Figure 1. System overview. Landmark models train on a laptop; image crops and their edits train M2 on the GPU cluster.](figures/system_overview.png)

**Synthetic data.** We edited real frames rather than generating new ones, so the eye openness, gaze and finger positions that define each meme carry over. Meme, look-alike and free-behavior frames are edited alike, so "looks edited" cannot stand for "is a meme". Each edit changes one face attribute plus clothing, background and lighting. Following Seo et al. (2026), each prompt describes the measured expression and tells the editor to keep the head, arms and hands unchanged. MediaPipe then re-checks every edit, rejecting it if the expression, head tilt, hands or arms moved, or if a skin-tone edit did not change measured skin tone (Chardon et al., 1991). On the same 96 edits, FLUX.2 [klein] (Black Forest Labs, n.d.) accepted 47.9% at 2.2 seconds each and Qwen-Image-Edit (Qwen Team, n.d.) 41.7% at 23.8 seconds, so klein made all three batches: 2,473, 3,081 and 8,317 accepted edits.

## 4. Evaluation

We used leave-one-person-out (LOPO) evaluation: train on three people, test on the fourth, never training on edits of the test person. Each configuration was trained with three seeds, and we treat a difference as real only if it exceeds about one standard deviation. Metrics are computed on what the screen would show after the smoother:

- **Clip macro-F1:** each clip is labelled with the meme shown longest, or no meme.
- **Clips detected:** the share of meme clips showing the correct meme.
- **False triggers per minute** during normal behavior.
- **Mirrored clip F1:** the same score on left-right flipped clips, since a tilt to either side is the same meme.

M0 is the baseline every model must beat. For synthetic data, a control arm adds the same source frames unedited, so a gain cannot come from simply seeing those frames more often.

## 5. Results

**First iteration.** We first compared M0 and M1 on one session from each of three people (Table 1).

Table 1. First iteration: three people, one session each, LOPO.
| Model | Frame macro-F1 | False triggers/min |
| --- | --- | --- |
| M0 rules | 0.26 | about 36 |
| M1 GRU, no augmentation | 0.72 | about 4 |
| M1 GRU, with augmentation | 0.68 | about 4 |

M1 detected 76% to 82% of meme clips about half a second after the pose began. Three problems stood out: false triggers were four times our target of one per minute, sleepy_squint was nearly unrecognized (F1 0.11), and augmentation seemed to hurt. An ablation traced the last to the mirror flip, which cut shrek_side_eye F1 from 0.77 to 0.38.

**Improvements.** We added a fourth person and more sessions, tuned the smoother for about one false trigger per minute, built the image model M2, and generated synthetic edits with a control arm. We also added a mirrored test. It showed that the flip only looked harmful because our clips show each meme to one side: without flip, M1's mirrored frame F1 fell to 0.54, so the flip stayed on. Finally, we tried two cheap fixes for false triggers: near-miss negatives for M1 (half-finished poses labelled no meme) and background swap for M2, which pastes the masked person onto Places365 indoor scenes (Zhou et al., 2018).

**Second iteration.** Table 2 and Figure 2 show the results with four people.

Table 2. Second iteration: four people, LOPO, mean ± sd over 3 seeds.
| Model | Clip F1 | Clips detected | False triggers/min | Mirrored clip F1 |
| --- | --- | --- | --- | --- |
| M0 rules | 0.356 | 0.323 | 10.5 | 0.356 |
| M1 GRU | **0.804 ± 0.003** | **0.801** | 3.03 ± 0.75 | **0.802** |
| M1 + near-miss | 0.770 ± 0.009 | 0.758 | 1.92 ± 0.63 | 0.783 |
| M2, real data only | 0.723 ± 0.020 | 0.671 | 0.91 ± 0.26 | 0.747 |
| M2 + control frames | 0.716 ± 0.038 | 0.660 | 1.10 ± 0.53 | 0.725 |
| M2 + synthetic edits | 0.754 ± 0.032 | 0.700 | 0.97 ± 0.07 | 0.774 |
| M2 + background swap | 0.724 ± 0.008 | 0.669 | 0.69 ± 0.15 | 0.723 |
| M2 + edits + swap | 0.739 ± 0.004 | 0.685 | **0.48 ± 0.16** | 0.726 |

![Figure 2. Clip macro-F1 against false triggers per minute (mean of 3 seeds). M0, at 10.5 per minute, lies off the chart.](figures/results_tradeoff.png)

Both learned models far exceed the rules. M1 detects the most memes but fires three times per minute during normal behavior, against about once for M2. Synthetic edits beat their control by 0.038 clip F1 and 0.049 mirrored clip F1, about one standard deviation. Background swap halved false triggers; it lowered the model's confidence rather than its accuracy, and at a threshold of 0.7 M2 with edits and swap reached 0.769 clip F1 at 1.24 false triggers per minute. That model runs our live demo at about 10 frames per second, and a browser version at about 20.

The synthetic gain was fragile. The first batch beat its control with three people but lost with four (0.706 against 0.732), and the largest batch lost to its control (0.649 against 0.666). sleepy_squint stayed weakest, with about 76% of its frames predicted as no meme, and shrek_side_eye got no usable edits because both editors pulled the sideways gaze back to the camera.

## 6. Outlook

We expected synthetic edits to clearly help the image model. The gain was real but small, and only one of three batches showed it, while background swap, which needs no generator, halved false triggers on its own. We did reach our practical goal: a live demo that recognizes memes on unseen people with about one false trigger per minute.

We learned that a control arm is essential when judging synthetic data, that a test set must cover what the system will face, as the mirror flip showed, and that comparing models at one fixed threshold mixes accuracy with confidence. Next, we would record sessions in new rooms and lighting to test generalization, give M2 a high-resolution face crop for the eye-based memes, combine M1's recall with M2's low false-trigger rate, and find out why the larger edit batch did not help before generating more.

## References

- Black Forest Labs. (n.d.). *FLUX.2-klein-4B* [Model card]. Hugging Face. https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
- Brooks, T., Holynski, A., & Efros, A. A. (2023). InstructPix2Pix: Learning to follow image editing instructions. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 18392–18402).
- Carney, M., Webster, B., Alvarado, I., Phillips, K., Howell, N., Griffith, J., Jongejan, J., Pitaru, A., & Chen, A. (2020). Teachable Machine: Approachable web-based tool for exploring machine learning classification. In *Extended Abstracts of the 2020 CHI Conference on Human Factors in Computing Systems* (pp. 1–8).
- Chardon, A., Cretois, I., & Hourseau, C. (1991). Skin colour typology and suntanning pathways. *International Journal of Cosmetic Science, 13*(4), 191–208.
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing* (pp. 1724–1734).
- He, R., Sun, S., Yu, X., Xue, C., Zhang, W., Torr, P., Bai, S., & Qi, X. (2023). Is synthetic data from generative models ready for image recognition? In *International Conference on Learning Representations*.
- Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). *MediaPipe: A framework for building perception pipelines* (arXiv:1906.08172). arXiv.
- Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P.-Y., Li, S.-W., Misra, I., Rabbat, M., Sharma, V., … Bojanowski, P. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*.
- Qwen Team. (n.d.). *Qwen-Image-Edit-2511* [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen-Image-Edit-2511
- Seo, H., Hong, M., Choi, S., Kim, J., & Oh, J. (2026). *Toward trustworthy portrait editing: Evaluation of demographic misrepresentation in I2I models* (arXiv:2602.16149). arXiv. https://arxiv.org/abs/2602.16149
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. In *2017 IEEE/RSJ International Conference on Intelligent Robots and Systems* (pp. 23–30).
- Trabucco, B., Doherty, K., Gurinas, M., & Salakhutdinov, R. (2024). Effective data augmentation with diffusion models. In *International Conference on Learning Representations*.
- Varol, G., Romero, J., Martin, X., Mahmood, N., Black, M. J., Laptev, I., & Schmid, C. (2017). Learning from synthetic humans. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 109–117).
- Wood, E., Baltrušaitis, T., Hewitt, C., Dziadzio, S., Cashman, T. J., & Shotton, J. (2021). Fake it till you make it: Face analysis in the wild using synthetic data alone. In *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 3681–3691).
- Yan, S., Xiong, Y., & Lin, D. (2018). Spatial temporal graph convolutional networks for skeleton-based action recognition. In *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1).
- Zhou, B., Lapedriza, A., Khosla, A., Oliva, A., & Torralba, A. (2018). Places: A 10 million image database for scene recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 40*(6), 1452–1464.
