# SwAV track: summary of all experiments (as of 2026-12-03)

Pascal's SwAV track for the image challenge. This file collects everything done so far in one
place: setup, how we measure, every ablation, and the leaderboard uploads. `PROGRESS.md` holds the
detailed log of the laptop phase (up to 2026-11-10); for everything later, this file is the record.

## Short version

- **Best configuration, now the `main.py` defaults (2026-12-03):** the configuration of the next
  point plus three extra crops per image that are always degraded (`--degraded-crops 3`, 4.12),
  exported with `--zoom-average` (4.8). Against `degrade0.3-mask0.3`, paired over seeds 0-2: clean
  challenge score +1.6 (SE 0.2; 0.784), shift mean +1.3 (SE 0.4; 0.763); every seed gains on clean
  images, and every shift gains. Seed 0 with the zoom export: 0.802 clean, 0.778 shift mean;
  its upload scored **0.7187**, our best leaderboard score, 4.4 points above the previous best and
  above the predicted 0.685-0.700. 800 epochs take 10-11 hours on an L40S.
- **Previous best configuration: batch 128, constant learning rate, 800 epochs, degraded training
  crops and masked views (`--degrade-probability 0.3 --mask-ratio 0.3`).** Local challenge score
  0.768 over seeds 0-2. Against degradation alone it is about equal on clean images (+0.3, SE 0.1;
  `main.py` score -0.2) and more robust: +1.9 points (SE 0.4) on the shift mean and +3.1 under JPEG
  compression (4.6). Its upload scored 0.647. Exported with the mirror-image average
  (`--flip-average`, 4.7), the same weights scored 0.6743.
- **Readout:** averaging the embeddings of each image and of its mirror image raises the local
  challenge score by 1.1 points (SE 0.3) and the shift mean by 0.9 (SE 0.1), with the same weights.
  On the leaderboard it added 2.7 points, more than the 0.3-0.5 we predicted (4.7). Pooling the raw
  feature maps instead of using the trained final layer is worse by 1-2.5 points. Averaging also
  over two enlarged centre crops (`--zoom-average`, 4.8) adds another 1.1 points (SE 0.1) clean and
  0.8 (SE 0.1) on the shift mean: 0.789 and 0.767 with the same weights. It has no leaderboard
  score of its own: the upload failed, and the next upload already used the newer weights of 4.12.
- **Tried on top of the best configuration without gain (4.9-4.11):** patch-level Sinkhorn targets
  for the masked views (clean -1.0, shift mean -2.5), a ResNet9 with magnitude-preserving layers
  instead of BatchNorm (-2.1 and -4.6), and six instead of four local crops (+0.8, SE 0.6, below
  the +1 we required; shift mean -0.1).
- **Degradation:** degrading 30% of the training crops (`--degrade-probability 0.3`) gives 0.764
  +/- 0.002 over 5 seeds, +1.3 points (SE 0.5) over the same seeds without it, ahead for every seed;
  `main.py` score also +1.3 (SE 0.4). Under degraded test images it gains +9.3 points (SE 0.3), and
  +6.7 under JPEG compression, which training never applies (4.5). Galaxy10, the weakest domain,
  gains most (+2.7 in-domain, +3.4 few-shot).
- **Leaderboard:** the degradation upload scored 0.6397, 1.6 points above the 1600-epoch upload
  although both have the same local clean score (0.765 against 0.766); the masked-views upload
  scored 0.647, again with the same clean score (0.767). Both lie about 2-3 points above what the
  clean-score lines predicted. The leaderboard rewards robustness that our clean scorers do not see,
  and the shift mean tracks it better than the clean score (5).
- **Previous plateau:** without degradation every long run ends at about 0.75-0.76, whatever we
  change: 800 or 1600 epochs (0.751 and 0.759, the difference is not significant), Sinkhorn epsilon
  0.05 or 0.03, larger local crops, or a larger encoder (narrow ResNet18). A cosine schedule ends
  lower (0.737). Two of these changes only speed up the start.
- **Larger encoder:** a narrow ResNet18 (4.37M parameters) gives the same challenge score as the
  ResNet9 (0.751 each) but a higher `main.py` score (0.762 against 0.748, about 3 SE). Its upload
  scored 0.6173, below the 1600-epoch ResNet9 upload (0.6233), so the leaderboard does not favour it.
- **Degraded images:** encoders trained on clean crops lose 4-25 points when the labelled images are
  noisy, blurred, downsampled or JPEG-compressed; an untrained encoder hardly changes. They seem to
  rely on fine detail. `shift_score.py` measures this next to the challenge score (4.5). Degrading a
  share of the training crops removes most of the loss.
- **Larger local crops** (0.14-0.4 of the image instead of 0.05-0.14) do not help (-0.8, not
  significant) and lower Galaxy10 few-shot by 3.9 points (about 2.5 SE), against our prediction.
- **Sinkhorn epsilon:** sharper targets learn faster. At 200 epochs epsilon 0.01-0.03 beats the
  paper's 0.05 by about 3 points (about 7 SE); at 800 epochs the difference is gone (+0.3). Epsilon
  0.1 collapses (0.270, below the untrained encoder), as the SwAV paper warns.
- **Proxy check:** nine scored uploads. Pearson with the leaderboard 0.845 for the challenge score and
  0.883 for the `main.py` score (Spearman 0.97 and 0.91); before the degradation upload both were
  above 0.95. Over the five trained models of 800 epochs or more, the shift mean correlates with the
  leaderboard much better than the clean score (Pearson 0.96 against 0.71); with the two later
  uploads, whose readouts raised the clean score more, the clean score correlates better (0.97
  against 0.86 over seven). Both proxies underestimated the last four uploads, each by 2-3 points or
  more. One local point is worth about 0.4-0.75 leaderboard points, depending on the uploads used.
- **What hurts:** stronger colour jitter (-2.3), blur (-1.4), learning rate 1e-3 instead of 5e-4
  (-2.2), a feature queue (-3.6, laptop phase), cosine decay instead of a constant rate (-1.4); larger
  local crops for Galaxy10 few-shot (-3.9).
- **No measurable effect:** 100 or 1000 prototypes instead of 300; batch 256 at 30 epochs.
- **Weakest domain:** Galaxy10 (0.59 in-domain, 0.55 few-shot at `b128-e800`, against 0.80-0.88 for
  the others; 0.61 and 0.58 with degradation).

## 1. Setup

| Setting | Value |
|---|---|
| Encoder | ResNet9 (`stable_pretraining.backbone.Resnet9`), 1024-dim output, 3.49M parameters, 13.3 MiB ONNX (cap 20 MiB). Option `--backbone resnet18-narrow` (branch `resnet18`): ResNet18 layout with stages of 40-80-160-320 channels, 3x3 stem, BatchNorm momentum 0.9 as in the ResNet9, 320-dim output zero-padded to 1024, 4.37M parameters, 16.7 MiB ONNX (results in 4.2) |
| Head | Projector 1024-1024-128, then prototypes (default 300) |
| Crops | 2 global (96 px, scale 0.14-1) + 4 local (48 px, scale 0.05-0.14; set with `--local-crop-area`) |
| Augmentation | Colour jitter 0.4, 0.4, 0.2, 0.1 (p = 0.8), grayscale; no blur, no solarize. Option `--degrade-probability` (default 0, off): each crop is degraded with this chance by Gaussian noise (sigma 0.02-0.10), blur (radius 0.5-2 px) or a lower resolution (0.33-0.75 of the side), one of them at random; JPEG is left out so the shift score keeps one unseen shift; 0.3 and 0.6 tested, 0.3 is the best configuration (4.5) |
| SwAV | Sinkhorn epsilon 0.05, 3 iterations (log space), temperature 0.1; prototypes frozen in epoch 1; targets from the global crops only. Option `--mask-ratio` (default 0, off): masked copies of the global crops as extra predictors (4.6) |
| Export | The backbone, zero-padded to 1024 features. Option `--flip-average` (default off): the exported encoder averages the embeddings of each image and of the image mirrored left-right (4.7) |
| Optimiser | AdamW, learning rate 5e-4, weight decay 0.05, constant. Optional: `--warmup-epochs` and `--lr-schedule cosine` (tested, worse) |
| Defaults in `main.py` | Batch 128, 200 epochs, seed 0; data loading in the main process. To be raised to 800 epochs (section 6) |
| Data | `data/train.parquet` only, labels never in the loss, no pretrained weights |

`main.py` without options trains batch 128 for 200 epochs. It needs a GPU with more than 11 GB of
memory. Every result in this file is repeated by passing its changed settings explicitly; the
30-epoch baseline on Hydra, for example, is `--batch-size 32 --epochs 30 --num-workers 4`.

Loader workers: all Hydra runs used `--num-workers 4`, the laptop runs and the default use 0 (the main
process). The default must run in an unknown retrain environment: on macOS a worker process can abort
when it exits (onnxruntime's telemetry thread, loaded through kornia), which ends the run; this hit
runs with very short epochs. Each worker draws its own augmentations, so a run with the defaults draws
other augmentations than the measured Hydra runs. It is the same recipe, but not the same run, and it
loads the data more slowly.

## 2. How we measure

- **Challenge score** (`challenge_score.py`, main measure): mirrors the pre-release evaluator. Mean of
  an in-domain part (ridge probe per domain, leave-one-out) and a few-shot part (10 images per class,
  20 fixed episodes), each averaged over EuroSAT, Galaxy10 and Imagenette. All images, including those
  of the few-shot classes, were seen (without labels) in training, so the few-shot part is not a test
  on new classes as on the leaderboard.
- **`main.py` score** (`evaluate.py`): one leave-one-out ridge probe over all 750 labelled images.
  It ranks some runs differently because it does not average per domain.
- **Shift score** (`shift_score.py`, from 2026-11-19): the challenge score on degraded copies of the
  labelled images (Gaussian noise 0.05 and 0.10, Gaussian blur radius 1 and 2, downsampling to 48 and
  32 pixels, JPEG quality 20), probes fit and tested on each degraded copy, plus their mean. Fixed
  seed, so every model sees the same images. The shifts are our choice: the public pre-release
  evaluator has evaluation splits named `shift_*` (for example noisy images) that it skipped when
  scoring, and we do not know whether the leaderboard uses such splits.
- **Seeds:** every configuration is trained with seeds 0-5 (laptop phase: 0-2).
- **Comparisons:** difference of means with standard error SE = sqrt(s1²/6 + s2²/6). We call a
  difference real when it is at least about 2 SE. A single run varies by about +/-1 point.
- **Last epoch only:** we never pick the best epoch or the best seed by score, since that would use
  labels for model selection. Uploads from 2026-11-16 on use seed 0 by rule.
- **Training curves:** with a constant learning rate, the kept model of epoch N of a long run
  (`--keep-evaluated-models`) stands for a run of N epochs. The `b128-e800` curve confirms this at
  epoch 200: 0.684, against 0.683 for the separate 200-epoch runs. This does not hold for the cosine
  schedule, whose rate depends on the planned length.

## 3. Phase 1: laptop (MacBook, MPS), 2026-11-06 to 2026-11-10

Three seeds each, batch 32, 30 epochs unless noted. Scores are `main.py` scores (see `PROGRESS.md`).

| Run | `main.py` score | Challenge score | Result |
|---|---:|---:|---|
| Untrained ResNet9 (floor) | 0.374 | 0.393 | Reference |
| SwAV baseline | 0.518 +/- 0.003 | 0.481 | +14.4 over the floor |
| Queue of 480 from epoch 2 | 0.483 +/- 0.013 | 0.457 | -3.6, lower for every seed: queue stays off |
| Paper augmentation (jitter 0.8, 0.8, 0.8, 0.2 + blur 0.5) | 0.457 +/- 0.032 | 0.455 | -6.1, lower for every seed: defaults stay |

The laptop and Hydra runs are not bit-identical (different hardware), so we compare only within
one phase.

## 4. Phase 2: Brown Hydra cluster, from 2026-11-10

One configuration per job array, seeds 0-5 in parallel, one GPU per seed. Scoring ran afterwards in
one CPU job. Batch 128 does not fit on an RTX 2080 Ti (11 GB); it ran on Titan RTX (24 GB), L40,
L40S and RTX A6000 (48 GB). The seeds of one configuration sometimes ran on different GPU types.

### 4.1 First wave, 2026-11-10 to 2026-11-12 (means over seeds 0-5)

| Configuration | Changed setting | Challenge score | In-domain | Few-shot | EuroSAT id / fs | Galaxy10 id / fs | Imagenette id / fs | `main.py` score | GPU |
|---|---|---:|---:|---:|---|---|---|---:|---|
| `b128-e200` | batch 128, 200 epochs | **0.683 +/- 0.009** | 0.703 | 0.664 | 0.850 / 0.820 | 0.524 / 0.435 | 0.734 / 0.738 | 0.684 | Titan RTX |
| `b128-e100` | batch 128, 100 epochs | 0.612 +/- 0.009 | 0.647 | 0.577 | 0.823 / 0.782 | 0.495 / 0.357 | 0.624 / 0.591 | 0.625 | Titan RTX |
| `e200` | 200 epochs | 0.592 +/- 0.011 | 0.619 | 0.564 | 0.806 / 0.765 | 0.415 / 0.326 | 0.636 / 0.602 | 0.625 | RTX 2080 Ti |
| `e100` | 100 epochs | 0.548 +/- 0.012 | 0.593 | 0.502 | 0.778 / 0.727 | 0.435 / 0.291 | 0.566 / 0.489 | 0.594 | RTX 2080 Ti |
| `b128-e30` | batch 128 | 0.511 +/- 0.012 | 0.559 | 0.463 | 0.728 / 0.697 | 0.463 / 0.298 | 0.486 / 0.394 | 0.515 | Titan RTX |
| `b256-e30` | batch 256 | 0.499 +/- 0.013 | 0.540 | 0.457 | 0.713 / 0.690 | 0.449 / 0.317 | 0.458 / 0.365 | 0.513 | L40S |
| `baseline-e30` | none (batch 32, 30 epochs) | 0.497 +/- 0.008 | 0.549 | 0.446 | 0.719 / 0.686 | 0.420 / 0.272 | 0.508 / 0.379 | 0.522 | RTX 2080 Ti |
| `k100-e30` | 100 prototypes | 0.491 +/- 0.012 | 0.540 | 0.442 | 0.716 / 0.677 | 0.409 / 0.269 | 0.497 / 0.380 | 0.509 | RTX 2080 Ti |
| `b128-lr1e-3-e30` | batch 128, learning rate 1e-3 | 0.489 +/- 0.008 | 0.540 | 0.438 | 0.709 / 0.685 | 0.461 / 0.281 | 0.450 / 0.347 | 0.501 | Titan RTX |
| `k1000-e30` | 1000 prototypes | 0.487 +/- 0.017 | 0.539 | 0.436 | 0.715 / 0.674 | 0.425 / 0.266 | 0.476 / 0.367 | 0.510 | RTX 2080 Ti |
| `blur-e30` | blur p = 0.5 | 0.484 +/- 0.007 | 0.543 | 0.424 | 0.719 / 0.662 | 0.413 / 0.254 | 0.497 / 0.356 | 0.513 | RTX 2080 Ti |
| `jitter-e30` | jitter 0.8, 0.8, 0.8, 0.2 | 0.475 +/- 0.010 | 0.530 | 0.419 | 0.694 / 0.638 | 0.423 / 0.266 | 0.472 / 0.354 | 0.495 | RTX 2080 Ti |

"+/-" is the standard deviation over the 6 seeds. "id / fs" = in-domain / few-shot.

Floor: the untrained ResNet9 for seeds 0-5 (`make_random_init.py`, CPU, so the same weights as the
start of every Hydra run of that seed) scores 0.386 +/- 0.011 (challenge) and 0.366 (`main.py`). For
seeds 0-2 the files are byte-identical to the laptop ones.

### 4.2 Second wave, 2026-11-12 to 2026-11-22 (all batch 128, means over seeds 0-5)

| Configuration | Changed setting | Challenge score | `main.py` score | GPU |
|---|---|---:|---:|---|
| `b128-e800-degrade0.3-mask0.3` | 800 epochs, degrade probability 0.3, mask ratio 0.3 | **0.768** (seeds 0-2) | 0.764 (seeds 0-2) | L40S |
| `b128-e800-degrade0.3` | 800 epochs, degrade probability 0.3 | **0.764 +/- 0.002** (5 seeds) | **0.762 +/- 0.005** | RTX A6000 (s0-2), Titan RTX (s4-5) |
| `b128-e800-degrade0.6` | 800 epochs, degrade probability 0.6 | 0.760 +/- 0.012 (seeds 0-2) | 0.747 +/- 0.005 | L40 |
| `b128-e1600` | 1600 epochs | 0.759 +/- 0.010 | 0.754 +/- 0.011 | Titan RTX (s0-2), RTX A6000 (s3-5) |
| `b128-e800-eps0.03` | 800 epochs, epsilon 0.03 | 0.754 +/- 0.005 | 0.746 +/- 0.011 | Titan RTX |
| `b128-e800-r18` | 800 epochs, narrow ResNet18 encoder | 0.751 +/- 0.007 | **0.762 +/- 0.005** | L40 (s0-2), RTX A6000 (s3-5) |
| `b128-e800` | 800 epochs | **0.751 +/- 0.007** | 0.748 +/- 0.009 | Titan RTX (s0-4), L40 (s5) |
| `b128-e800-local0.14-0.4` | 800 epochs, local crops 0.14-0.4 of the image | 0.742 (5 seeds) | not read | L40 (s0-3), Titan RTX (s5) |
| `b128-e800-cos` | 800 epochs, 10 warm-up epochs, cosine decay to 0 | 0.737 +/- 0.009 | 0.731 +/- 0.006 | RTX A6000 (s0-2), L40 (s3-5) |
| `b128-e200-eps0.02` | epsilon 0.02 | 0.715 +/- 0.007 | 0.721 +/- 0.007 | Titan RTX |
| `b128-e200-eps0.03` | epsilon 0.03 | 0.715 +/- 0.007 | 0.714 +/- 0.008 | Titan RTX |
| `b128-e200-eps0.01` | epsilon 0.01 | 0.711 +/- 0.005 | 0.717 +/- 0.011 | RTX A6000, Titan RTX |
| `b128-e200` (from 4.1) | epsilon 0.05 (default) | 0.683 +/- 0.009 | 0.684 +/- 0.008 | Titan RTX |
| `b128-e200-eps0.1` | epsilon 0.1 | 0.270 +/- 0.020 | 0.264 +/- 0.021 | RTX A6000, Titan RTX |

`b128-e800-local0.14-0.4` uses seeds 0-3 and 5. Seed 4 is left out: its cluster job was restarted, so
its run is not certain to be complete. `b128-e800-degrade0.6` was a 3-seed screen. `b128-e800-degrade0.3`
uses seeds 0-2, 4 and 5: seed 3 ran at half speed on its node (71 s per epoch, epoch 516 after 10
hours) and was stopped, since it would not have finished within the time limit; its partial run is
kept as `runs/cancelled-hydra-b128-e800-degrade0.3-s3` and not scored. Comparisons with `b128-e800`
pair the same seeds.

Untrained narrow ResNet18 (floor, `make_random_init.py SEED resnet18-narrow`, seeds 0-5, the same
weights the runs start from): challenge score 0.366 +/- 0.010, against 0.386 +/- 0.011 for the ResNet9.

Per domain at 800 epochs (challenge score parts, means over seeds; difference to `b128-e800` in points,
SE in brackets):

| Domain, part | `b128-e800` | `b128-e800-local0.14-0.4` (5 seeds) | `b128-e800-r18` | `b128-e800-degrade0.3` (5 seeds) |
|---|---:|---:|---:|---:|
| EuroSAT in-domain | 0.883 | 0.881 (-0.1, 0.6) | 0.890 (+0.8, 0.6) | 0.886 (+0.5, 0.5) |
| EuroSAT few-shot | 0.874 | 0.866 (-0.7, 0.5) | 0.875 (+0.1, 0.4) | 0.865 (-0.9, 0.6) |
| Galaxy10 in-domain | 0.582 | 0.590 (+0.8, 1.3) | 0.591 (+0.9, 1.1) | **0.613 (+2.7, 0.4)** |
| Galaxy10 few-shot | 0.548 | **0.509 (-3.9, 1.6)** | 0.548 (-0.0, 1.2) | **0.584 (+3.4, 0.9)** |
| Imagenette in-domain | 0.804 | 0.804 (-0.1, 1.0) | 0.810 (+0.5, 0.8) | 0.814 (+1.2, 1.2) |
| Imagenette few-shot | 0.812 | 0.803 (-0.9, 0.5) | **0.792 (-2.0, 0.3)** | 0.823 (+1.1, 0.3) |

The `b128-e800` column is the mean over seeds 0-5; the differences of the 5-seed runs pair the same
5 seeds. `b128-e800-degrade0.6` (seeds 0-2) moves in the same direction on Galaxy10 (+4.2 in-domain,
SE 0.5; +4.6 few-shot, SE 2.4) and loses on EuroSAT few-shot (-2.2, SE 1.2). Per-domain scores of
the other second-wave runs were not read.

Training curves (challenge score, means over seeds 0-5, every 50 epochs for the 800-epoch runs and
every 100 for `b128-e1600`):

| Epoch | 50 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 1000 | 1200 | 1400 | 1600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `b128-e800` | 0.535 | 0.604 | 0.684 | 0.717 | 0.730 | 0.738 | 0.743 | 0.748 | 0.751 | | | | |
| `b128-e800-eps0.03` | 0.614 | 0.675 | 0.713 | 0.731 | 0.737 | 0.739 | 0.747 | 0.747 | 0.754 | | | | |
| `b128-e800-cos` | 0.558 | 0.629 | 0.691 | 0.718 | 0.732 | 0.738 | 0.737 | 0.737 | 0.737 | | | | |
| `b128-e800-r18` | 0.539 | 0.604 | 0.677 | 0.710 | 0.728 | 0.734 | 0.746 | 0.747 | 0.751 | | | | |
| `b128-e1600` | | 0.604 | 0.683 | 0.713 | 0.729 | 0.738 | 0.744 | 0.745 | 0.749 | 0.751 | 0.756 | 0.762 | 0.759 |
| `b128-e800-degrade0.3` (5 seeds) | 0.519 | 0.594 | 0.687 | 0.721 | 0.739 | 0.742 | 0.752 | 0.755 | 0.764 | | | | |
| `b128-e800-degrade0.3-mask0.3` (seeds 0-2) | 0.570 | 0.648 | 0.725 | 0.747 | 0.752 | 0.762 | 0.768 | 0.772 | 0.768 | | | | |

The cosine curve's points before epoch 800 are not runs of that length: its learning rate depends on
the planned 800 epochs. Paired with the same 5 seeds of `b128-e800`, the degradation run is behind
up to epoch 150 (-1.2 to -1.8 points) and ahead at every point from epoch 200 on (+0.1 to +1.3; from
epoch 350 on +0.3 to +1.3).

### 4.3 Ablations, one factor at a time (challenge score, difference in points)

| Question | Comparison | Difference (SE) | Verdict |
|---|---|---:|---|
| Longer training? | `e100` vs `baseline-e30` | +5.0 (0.6) | Helps; largest gain on Imagenette few-shot (+11.0) |
| | `e200` vs `e100` | +4.4 (0.7) | Still helps |
| Larger batch? | `b128-e30` vs `baseline-e30` | +1.4 (0.6) | Small gain, mostly Galaxy10 in-domain (+4.3) |
| | `b128-e100` vs `e100` | +6.4 (0.6) | Gain grows with training length |
| | `b128-e200` vs `e200` | +9.2 (0.6) | Gain grows further; Galaxy10 +10.9 in both parts |
| | `b256-e30` vs `b128-e30` | -1.2 (0.7) | No measurable difference |
| Longer training at batch 128? | `b128-e100` vs `b128-e30` | +10.1 (0.6) | Helps |
| | `b128-e200` vs `b128-e100` | +7.1 (0.5) | Helps |
| | `b128-e800` vs `b128-e200` | +6.8 (0.5) | Helps; the curve flattens after about 400-500 epochs |
| | `b128-e1600` vs `b128-e800` | +0.8 (0.5) | Not significant (`main.py` score: +0.6, SE 0.6) |
| Learning rate 1e-3 at batch 128? | `b128-lr1e-3-e30` vs `b128-e30` | -2.2 (0.6) | Hurts, mostly Imagenette; keep 5e-4 |
| Cosine schedule? | `b128-e800-cos` vs `b128-e800` | -1.4 (0.5) | Hurts (`main.py` score: -1.7, SE 0.4); ahead early, flat from epoch 400 |
| Sinkhorn epsilon at 200 epochs? | `eps0.03` vs `b128-e200` (0.05) | +3.2 (0.5) | Helps |
| | `eps0.02` vs `b128-e200` | +3.2 (0.5) | Helps; same as 0.03 |
| | `eps0.01` vs `b128-e200` | +2.8 (0.4) | Helps; same as 0.02 and 0.03 within noise |
| | `eps0.1` vs `b128-e200` | -41.3 (0.9) | Collapse, below the untrained encoder |
| Sinkhorn epsilon at 800 epochs? | `b128-e800-eps0.03` vs `b128-e800` | +0.3 (0.4) | No measurable difference |
| Larger local crops? | `b128-e800-local0.14-0.4` (5 seeds) vs `b128-e800` | -0.8 (0.5) | No measurable difference overall; Galaxy10 few-shot -3.9 (1.6) |
| Larger encoder? | `b128-e800-r18` vs `b128-e800` | +0.1 (0.4) | No difference by challenge score; `main.py` score +1.4 (0.4) |
| Degraded training crops? | `b128-e800-degrade0.3` vs `b128-e800` (seeds 0-2, 4, 5, paired) | +1.3 (0.5) | Helps, every seed ahead; `main.py` score +1.3 (0.4); shift mean +9.3 (0.3) |
| | `b128-e800-degrade0.6` vs `b128-e800` (seeds 0-2, paired) | +1.4 (1.1) | Not significant on clean images (`main.py` score -0.2, SE 0.8); shift mean +9.6 (0.9) |
| Masked views? | `b128-e800-degrade0.3-mask0.3` vs `b128-e800-degrade0.3` (seeds 0-2, paired) | +0.3 (0.1) | About equal on clean images (`main.py` score -0.2, SE 0.1); shift mean +1.9 (0.4); far ahead early (+5.6 at epoch 150) |
| Number of prototypes? | `k100-e30` vs `baseline-e30` | -0.6 (0.6) | No measurable difference |
| | `k1000-e30` vs `baseline-e30` | -1.0 (0.8) | No measurable difference |
| Blur? | `blur-e30` vs `baseline-e30` | -1.4 (0.5) | Hurts, mostly few-shot |
| Stronger colour jitter? | `jitter-e30` vs `baseline-e30` | -2.3 (0.5) | Hurts, most on EuroSAT few-shot (-4.8) |

Notes on interpretation:
- Batch 128 makes 4 times fewer optimiser steps per epoch than batch 32, so the batch comparisons are
  at equal epochs, not equal steps. Even so, batch 128 wins, and its lead grows with training length.
- The laptop augmentation ablation changed jitter and blur together (-6.1). On Hydra each hurts on
  its own.
- The two scorers disagree on `b128-e100` vs `e200`: equal by `main.py` score (0.625 each), +2.0 for
  `b128-e100` by challenge score. The per-domain average weights Galaxy10, where batch 128 helps
  most, as much as the other domains.
- **Epsilon.** The SwAV paper sets epsilon to 0.05 for all runs and does not vary it; it states that a
  high epsilon "generally leads to a trivial solution" in which all samples collapse, and therefore
  keeps epsilon low (Caron et al. 2020, section 3.1 and appendix A.1). Our sweep confirms the collapse
  at 0.1 and adds that 0.01-0.03 learn faster than 0.05. The 800-epoch curves show that the gain is
  speed, not a higher end point: epsilon 0.03 leads by +7.9 at epoch 50, +2.9 at 200 and +0.7 at 400,
  and both runs end at 0.75. `sinkhorn()` in `swav.py` works in log space, so a small epsilon cannot
  overflow.
- **Cosine.** The warm-up plus cosine schedule leads early (+2.3 at epoch 50, probably the warm-up;
  not tested separately) and stops improving at about epoch 400, while the constant rate still gains
  2 points. A guess, not tested: the model still learns at epoch 400, and cosine lowers the rate
  towards 0 before it is done.
- **Local crops.** Hypothesis: 8 of the 10 loss terms predict a target from a local crop, and at
  5-14% of a 96-pixel image a local crop covers only 21-36 pixels (in the paper's 224-pixel images,
  50-84), so it may miss the structure, above all of the galaxies. Prediction, fixed before the run:
  larger local crops raise the end point by at least 2 SE, most on Galaxy10. Result: the run leads
  early (curve over all six seeds: +4.8 at epoch 50) and ends 0.8 lower, and Galaxy10 few-shot drops
  by 3.9 points. The prediction failed in the opposite direction. A guess, not tested: predicting the
  whole image from a small crop is what makes the encoder learn the fine galaxy structure; larger
  local crops overlap the range of the global crops (0.14-1) and make the task easier.
- **Larger encoder.** Prediction, fixed before the run: if capacity sets the limit, the narrow
  ResNet18 ends at least 2 SE above 0.751. Result: 0.751, the same; its curve is a little slower
  early and meets the ResNet9 curve from epoch 400 on. The `main.py` score, however, rises by 1.4
  points (about 3 SE). The per-domain table shows why the two scores disagree: the ResNet18 is
  slightly better in-domain everywhere, but 2.0 points worse on Imagenette few-shot, and the challenge
  score gives few-shot half the weight. A guess, not tested: the ResNet18 outputs 320 features instead
  of 1024, which may matter for a probe fit on 10 images per class.
- **Plateau.** Before the degradation runs, no setting ended above about 0.76: neither twice the
  epochs, sharper targets, larger local crops nor a larger encoder. We read this as a limit set by
  the 7,500 training images or by SwAV at this size. The degradation run is the first to end
  measurably above the plateau (0.764, +1.3), so the limit was at least partly in what the encoder
  learns from clean crops, not only in data or capacity. The gain on clean images is small; the
  gain on degraded images is large (4.5).

### 4.4 Diagnostics (`swav_diagnostics.py`)

The script loads a run's `checkpoint.pt` and reports the entropy of the Sinkhorn targets and how the
training images spread over the 300 prototypes, overall and per domain (labels are used for this
split only). Run on the six `e200` (batch 32) and six `b128-e200` checkpoints, in eval mode, means
over seeds:

| | `e200` (batch 32) | `b128-e200` (batch 128) |
|---|---:|---:|
| Prototypes used (of 300) | 245 | 296 |
| Effective number of prototypes | 143 | 239 |
| Prototypes used by the labelled Galaxy10 images | 62 | 98 |
| Target entropy, measured at batch 32 (nats) | 3.26 | 2.84 |
| Target entropy, measured at batch 128 (nats) | 3.08 | 2.24 |

The batch-128 models spread the images over more prototypes and produce sharper targets. The
laptop observation that Galaxy10 shares only 4 prototypes (one 30-epoch run) does not hold for the
200-epoch models. The epsilon sweep (4.3) then changed the target sharpness directly: sharper targets
speed up learning, but do not raise the end point.

### 4.5 Robustness to degraded images (`shift_score.py`)

First measurement on 2026-11-19, one seed per model (the uploaded files; the untrained encoder is
`make_random_init.py 0`). Challenge score on the clean labelled images, and the change in points under
each shift:

| Shift | Untrained ResNet9 | `b128-e800` s5 | `b128-e1600` s0 | `b128-e800-r18` s0 |
|---|---:|---:|---:|---:|
| Clean | 0.384 | 0.761 | 0.766 | 0.755 |
| Noise 0.05 | -1.3 | -12.6 | -12.4 | -7.4 |
| Noise 0.10 | -2.0 | -19.3 | -24.6 | -14.5 |
| Blur radius 1 | +0.7 | -3.9 | -4.9 | -4.1 |
| Blur radius 2 | -1.1 | -14.2 | -12.9 | -17.1 |
| Downsampled to 48 px | -0.4 | -5.3 | -5.4 | -4.6 |
| Downsampled to 32 px | -0.9 | -12.0 | -9.3 | -9.5 |
| JPEG quality 20 | -0.1 | -14.5 | -16.8 | -11.4 |
| **Mean over the shifts** | 0.376 | **0.644** | **0.642** | **0.657** |

- Training makes the encoders sensitive to degraded images: the untrained encoder hardly changes, the
  trained ones lose up to 25 points. Galaxy10 few-shot suffers most (for `b128-e800` s5 from 0.562 to
  0.373 under JPEG compression).
- Our reading, not yet tested: SwAV on clean crops learns to rely on fine, high-frequency detail, and
  longer training strengthens this (`b128-e1600` loses more under strong noise than `b128-e800`; one
  seed each). The narrow ResNet18 is more robust to noise and JPEG, and leads on the mean over the
  shifts although it is slightly behind on clean images.
- The mean over the shifts (0.64-0.66) lies much closer to our leaderboard scores (0.55-0.62) than the
  clean score does. If the leaderboard includes degraded images, this would explain why the
  leaderboard compresses our local gains and why five changes that did not raise the clean score
  plateau also did not move the leaderboard. This is a hypothesis.
- Prediction, fixed before its refresh: if degraded images matter on the leaderboard, the ResNet18
  upload of 2026-11-19 lands above the 1600-epoch upload (0.6233), unlike what the clean-score line
  predicts (0.612). Result: 0.6173, between the two lines and below 0.6233. The prediction failed,
  but the test was weak: the ResNet18 leads on the shift mean by only 1.5 points.

**Degraded training crops (`--degrade-probability`, 2026-11-19 to 2026-11-21).** With the given
probability, each training crop (global and local) is degraded by one of Gaussian noise, blur or a
lower resolution, at a random strength (section 1). JPEG compression is left out of training on
purpose, so the shift score keeps one shift the encoder never saw. Prediction, fixed before the runs:
the shift mean rises clearly, also under JPEG, and the clean score drops at most slightly.

Shift score, means over the seeds, difference to `b128-e800` paired by seed in points (SE):

| Shift | `b128-e800` (seeds 0-2, 4, 5) | `b128-e800-degrade0.3` (same seeds) | `b128-e800-degrade0.6` (seeds 0-2) |
|---|---:|---:|---:|
| Clean | 0.751 | 0.764 (+1.3, 0.5) | 0.760 (+1.4, 1.1) |
| Noise 0.05 | 0.636 | 0.751 (+11.5, 0.6) | 0.743 (+11.1, 1.5) |
| Noise 0.10 | 0.538 | 0.719 (+18.1, 1.4) | 0.718 (+19.3, 1.8) |
| Blur radius 1 | 0.720 | 0.757 (+3.7, 0.2) | 0.752 (+3.3, 0.7) |
| Blur radius 2 | 0.610 | 0.726 (+11.6, 0.7) | 0.729 (+12.2, 1.5) |
| Downsampled to 48 px | 0.702 | 0.751 (+4.9, 0.4) | 0.751 (+5.0, 0.9) |
| Downsampled to 32 px | 0.646 | 0.730 (+8.3, 0.3) | 0.736 (+9.0, 0.3) |
| JPEG quality 20 (not in training) | 0.613 | 0.680 (+6.7, 0.5) | 0.688 (+7.4, 0.3) |
| **Mean over the shifts** | 0.638 | **0.731 (+9.3, 0.3)** | **0.731 (+9.6, 0.9)** |

The `b128-e800-degrade0.6` differences pair seeds 0-2 of `b128-e800` (clean 0.747, shift mean 0.635).

- The prediction holds on all three counts. Every seed gains at least 8.4 points on the shift mean
  and 5.1 under JPEG, which training never applied: the encoder relies less on fine detail in
  general, not only on the three degradations it saw.
- The clean score does not drop; it rises by 1.3 points for p = 0.3, ahead for every seed. Most of
  the gain is on Galaxy10 (+2.7 in-domain, +3.4 few-shot; per-domain table in 4.2). The curve (4.2)
  shows the cost early: the degradation run is behind
  up to epoch 150 and ahead from epoch 200 on.
- p = 0.3 and p = 0.6 give the same shift mean. p = 0.6 is not better on clean images by `main.py`
  score and loses on EuroSAT few-shot, so 0.3 is the setting we keep.
- Our reading, not tested: with clean crops, SwAV can match the views of an image by fine texture;
  degraded crops remove that shortcut, so the prototypes have to rest on coarser structure, which
  also survives the shifts. That Galaxy10, where fine texture is least informative about the class,
  gains most fits this reading.
- Leaderboard: seed 0 of `b128-e800-degrade0.3` was uploaded on 2026-11-20 (section 5). Prediction,
  fixed before the refresh: 0.617-0.621 if the leaderboard follows the clean score (both lines),
  0.64 or more if degraded images count. Result: **0.6397**, about 2 points above both clean-score
  lines (2.3 and 3.6 times their residual spread) and on the 0.64 boundary. The uploaded model has
  the same clean score as the 1600-epoch upload (0.765 against 0.766), yet the leaderboard is 1.6
  points higher.
  The leaderboard rewards robustness that our clean scorers do not see. Its gain (1.6 points) is much
  smaller than the local shift gain (9 points), so it contains such shifts at most in part, or other
  ones; which, we do not know.

### 4.6 Masked views (`--mask-ratio`, branch `masking`, 2026-11-21 to 2026-11-22)

Every global crop gets a copy in which a share of its 144 patches of 8x8 pixels is set to zero (the
mean colour after normalisation). Like a local crop, the copy predicts the Sinkhorn targets of both
global crops; the loss is unchanged and has 14 instead of 10 terms. The encoder has to infer the
hidden parts from the rest of the image. This follows the idea of Masked Siamese Networks (Assran et
al., 2022), which match a masked view to the prototype assignment of an unmasked one, but keeps
SwAV's Sinkhorn targets and needs no teacher network. On a CNN the masked copy is close to random
erasing; the patch grid matches the ResNet9's last feature map (12x12), so a later step can give each
hidden position its own Sinkhorn target.

- Details: the masked copies have a backbone pass of their own before the unmasked global crops, so
  the exported BatchNorm statistics never come from masked images; the hidden patches are drawn from
  a generator of their own, so the augmentations stay the same as without masking. A training step
  takes about 1.7 times as long (two more 96-pixel passes).
- Screen: planned with ratios 0.3 and 0.6; for time, only ratio 0.3 was run, with
  `--degrade-probability 0.3`, 800 epochs, seeds 0-2 (L40S), paired with `b128-e800-degrade0.3`. A
  400-epoch run of the same setting (Titan RTX) gave an early look.
- Prediction, fixed before the runs: if the masked copies work as in label-efficient learning, the
  few-shot part rises most and the challenge score ends at least 2 SE above `b128-e800-degrade0.3`;
  if they only act like random erasing, the change is at most about 1 point either way.

Results at epoch 800, means over seeds 0-2, difference paired by seed in points (SE) and the
smallest difference of a single seed:

| Measure | `b128-e800-degrade0.3` | `b128-e800-degrade0.3-mask0.3` | Difference (SE) | Smallest |
|---|---:|---:|---:|---:|
| Challenge score (clean) | 0.765 | 0.768 | +0.3 (0.1) | +0.1 |
| `main.py` score | 0.766 | 0.764 | -0.2 (0.1) | -0.4 |
| In-domain / few-shot | 0.772 / 0.759 | 0.771 / 0.765 | -0.1 (0.3) / +0.6 (0.5) | |
| EuroSAT in-domain / few-shot | 0.892 / 0.870 | 0.899 / 0.882 | +0.7 (0.4) / +1.2 (0.5) | |
| Galaxy10 in-domain / few-shot | 0.610 / 0.584 | 0.593 / 0.586 | -1.7 (0.9) / +0.2 (1.4) | |
| Imagenette in-domain / few-shot | 0.813 / 0.823 | 0.822 / 0.826 | +0.9 (1.5) / +0.3 (0.4) | |
| Noise 0.05 / 0.10 | 0.751 / 0.721 | 0.763 / 0.743 | +1.2 (0.4) / +2.1 (0.6) | |
| Blur radius 1 / 2 | 0.758 / 0.729 | 0.767 / 0.754 | +0.9 (0.4) / +2.4 (0.7) | |
| Downsampled to 48 / 32 px | 0.749 / 0.732 | 0.766 / 0.749 | +1.7 (0.2) / +1.6 (0.2) | |
| JPEG quality 20 (in neither training) | 0.677 | 0.707 | +3.1 (0.6) | +1.9 |
| **Mean over the shifts** | 0.731 | **0.750** | **+1.9 (0.4)** | +1.4 |

Training curve (challenge score, seeds 0-2, difference paired by seed): +5.1 to +5.6 points at epochs
50-150, +2.6 to +3.6 at 200-300, +1.3 to +2.1 from 350 to 750, and +0.3 at 800. Between epochs 750
and 800 the degradation run rises by 0.9 while the masked run drops by 0.3, so the end point is the
least favourable point of the curve; averaged over epochs 600-800 the masked run leads by 1.3. The
400-epoch run gave the same picture at epoch 400 (seeds 1 and 2: clean +1.2, shift mean +2.1).

- Faster per epoch, not per unit of compute: a masked epoch costs about 1.7 times as much. The masked
  run reaches 0.747 at epoch 300, about the compute of 510 plain epochs; the degradation run reaches
  0.747 between epochs 550 and 600. Measured in compute, the masked run is at most a little faster.
- On clean images the end gain is small: +0.3 at epoch 800, about +1.3 over the last 200 epochs. The
  0.3 points are formally 3 SE, but an SE from three differences is unreliable and the `main.py`
  score moves the other way. In substance this is the second branch of the prediction (at most about
  1 point); the direction on few-shot (+0.6 against -0.1 in-domain) fits the first, but is not
  significant.
- Robustness rises at every shift and for every seed (shift mean at least +1.4), most under JPEG
  compression (+3.1), which neither the degradation nor the masking applies. Hiding parts of a view
  seems to make the encoder rely less on any single local detail.
- Galaxy10 in-domain drops (-1.7, SE 0.9), EuroSAT gains (+1.2 few-shot). Our reading, not tested:
  a galaxy is a small object in the centre of the image, so hidden patches often cover the object
  itself; a satellite image is uniform texture, so hidden patches can be inferred from their
  surroundings.
- Leaderboard: seed 0 was uploaded on 2026-11-21. Prediction, fixed before the refresh: 0.618-0.624
  from the clean-score lines, about 0.64-0.645 if robustness counts, and below 0.63 against the
  robustness reading. Result: **0.647**, our best, 0.7 above the degradation upload with the same
  clean score (0.767 against 0.765).
- Open: whether the gain comes from the masking or only from two more views per step (a control with
  two unmasked extra copies would tell), other mask ratios, and the patch-level step: a Sinkhorn
  target for every hidden position of the 12x12 feature map.

### 4.7 Readout: what the exported encoder outputs (2026-11-30)

The exported ResNet9 max-pools its last feature map (256 x 12 x 12) to 2 x 2 and maps the 1024 values
through its final linear layer, which SwAV trains. Our group's DINO and LeJEPA tracks gained by pooling
their encoders' feature maps differently (concatenating average and max pooling, adding the standard
deviation). Since only the export changes, we compared readouts on the same trained weights, the
three `b128-e800-degrade0.3-mask0.3` seeds, scored with `shift_score.py` (CPU; the current readout
reproduces the cluster scores exactly). Prediction, fixed before the run: a readout that helps raises
the challenge score by at least 1 point for every seed; one that loses more than 1 point on the shift
mean is no candidate.

Difference to the current readout, paired by seed, in points (SE):

| Readout | Features | Clean | Few-shot | Shift mean |
|---|---:|---:|---:|---:|
| Current, averaged over the image and its mirror image | 1024 | **+1.1 (0.3)** | +0.8 (0.1) | **+0.9 (0.1)** |
| Last map: mean + max | 512 | -1.3 (0.2) | -2.7 (0.0) | -2.3 (0.2) |
| Last map: mean + max + std | 768 | -1.1 (0.1) | -2.4 (0.1) | -2.1 (0.2) |
| The same, averaged with the mirror image | 768 | -0.3 (0.2) | -1.5 (0.3) | -1.0 (0.4) |
| Last two maps (24 x 24, 12 x 12): mean + std | 1024 | -2.5 (0.1) | -4.6 (0.3) | -3.9 (0.4) |
| The same, averaged with the mirror image | 1024 | -1.3 (0.1) | -3.6 (0.4) | -2.7 (0.3) |

- Averaging over the image and its mirror image helps for every seed (clean +0.6 to +1.5), under
  every shift (+0.6 to +1.2) and in every domain, most for Galaxy10 in-domain (+2.7, SE 1.0). Means:
  clean 0.779 instead of 0.768, shift mean 0.759 instead of 0.750. Training flips half of all crops,
  so the encoder should give an image and its mirror image the same embedding; averaging evens out
  where it does not quite, and no class in these domains depends on left and right. The prediction
  holds on average but not for every seed (smallest +0.6).
- Every pooling of the raw feature maps is worse, most on few-shot and under shifts. Unlike the
  encoders of the other tracks, which output an average-pooled map, ours ends in a trained linear
  layer; bypassing it loses information, as the export of the trunk alone did on 2026-11-19 (-2.1).
  The higher-resolution 24 x 24 map makes the encoder more sensitive to degraded images.
- Cost: the same weights and file size, two passes per image at inference. `main.py --flip-average`
  exports this encoder; it changes neither training nor the default export (checked byte for byte).
- Leaderboard: we uploaded the seed-0 model with this export (2026-11-30). Prediction, fixed before
  the refresh: 0.650-0.652 (0.647 plus the +1.1 local gain at the lines' slope of about 0.5); below
  0.645 would argue against the readout. It scored **0.6743**, 2.7 points above the same weights with
  the current export. Since the weights are identical, the gain comes from the readout alone, not from
  seed noise. The prediction held in direction but underestimated the size. Locally only Galaxy10
  in-domain gained as much (+2.7); why the leaderboard gains more than our clean and shift scores
  is open (one upload).

### 4.8 Zoom readout (`--zoom-average`, 2026-12-01)

Since averaging over the mirror image helped, we also averaged over enlarged views, again on the
same weights (the three `b128-e800-degrade0.3-mask0.3` seeds, `shift_score.py` on CPU). Training
crops cover 14-100% of an image and are resized to 96 pixels, so the encoder has seen enlarged image
parts; at test time it only sees the whole image.

Difference to the mirror-image average (4.7), paired by seed, in points (SE):

| Export (each view also mirrored) | Views | Clean | Shift mean |
|---|---:|---:|---:|
| Centre crops of 96 and 80 px, resized to 96 | 4 | +0.3 (0.1) | +0.7 (0.1) |
| **Centre crops of 96, 80 and 64 px, resized to 96** | 6 | **+1.1 (0.1)** | **+0.8 (0.1)** |
| Whole image resized to 144 px | 2 | +1.4 (0.3) | -1.4 (0.2) |

- The three-crop version gains for every seed (clean +0.9 to +1.3, shift mean +0.6 to +1.0). Means:
  clean 0.789, shift mean 0.767; against the plain export +2.1 (SE 0.1) and +1.7 (SE 0.2).
- Enlarging the whole image to 144 px raises the clean score most but loses under every kind of
  degradation: the larger feature map seems to weight fine detail more, as the 24 x 24 map did in 4.7.
- `main.py --zoom-average` exports this encoder (`swav.ZoomFlipAverage`); it already includes the
  mirror images, so it cannot be combined with `--flip-average`. Training and the default export are
  unchanged; the export reproduces the study's scores exactly. The crops are enlarged with
  `F.interpolate(scale_factor=...)`; a fixed output `size` breaks the ONNX export of the adaptive
  pooling. Cost: the same weights and file size, six passes per image at inference.
- Leaderboard: we prepared the seed-0 file with the prediction 0.680-0.690 (at least 0.678 would
  support the zoom readout, below 0.672 argue against it). The upload failed on 2026-12-01 because
  of an error on the leaderboard side. When uploads worked again, the run of 4.12 was ready, so we
  uploaded its seed 0 with the zoom export instead. The zoom readout alone therefore has no
  leaderboard score.

### 4.9 Patch-level targets for the masked views (`--patch-prototypes`, branch `patch-swav`, 2026-12-01)

The step that 4.6 left open: besides the image-level loss, every hidden position of a masked copy
predicts the Sinkhorn assignment of the same position in the unmasked global crop. A patch head
(1x1 convolutions 256-512-128 on the 12 x 12 feature map) and 256 patch prototypes, with their own
Sinkhorn step, produce these targets; the patch loss is added with weight 1. The default (0 patch
prototypes) is unchanged byte for byte.

Run `b128-e800-degrade0.3-mask0.3-patch256`, seeds 0-2, paired with `b128-e800-degrade0.3-mask0.3`.
Prediction, fixed before the run: useful if the challenge score at epoch 800 rises by at least
1 point and the shift mean loses at most 1 point.

| Measure | `degrade0.3-mask0.3` | `+ patch256` | Difference (SE) |
|---|---:|---:|---:|
| Challenge score (clean) | 0.768 | 0.758 | -1.0 (0.4) |
| In-domain / few-shot | | | -0.7 / -1.4 (0.4) |
| Mean over the shifts | 0.750 | 0.725 | -2.5 (0.3) |

Every seed (clean -0.3 to -1.7) and every shift loses, most JPEG (-3.6), noise 0.10 and blur
radius 2 (-3.2 each). The prediction fails on both counts; the patch loss stays out of the recipe.
Our reading, not tested: the per-position targets reward exactly the local detail that degraded
images destroy.

### 4.10 Magnitude-preserving ResNet9 (`--backbone resnet9-mp`, branch `mp-resnet9`, 2026-12-01)

A ResNet9 with the same layout, in which BatchNorm is replaced by magnitude-preserving layers (Karras
et al., 2024, "Analyzing and Improving the Training Dynamics of Diffusion Models"): convolutions with
zero-mean filters of unit length, normalised again after every step; a leaky ReLU (slope 0.2) scaled
to keep unit variance; residual sums weighted 0.7 / 0.3 and rescaled. Without BatchNorm, training and
inference behave the same. The learning rate (5e-4) and the constants are untuned.

Run `b128-e800-degrade0.3-mask0.3-mp`, seeds 0-2, paired with `b128-e800-degrade0.3-mask0.3`, with the
same prediction as in 4.9:

| Measure | `degrade0.3-mask0.3` | `resnet9-mp` | Difference (SE) |
|---|---:|---:|---:|
| Challenge score (clean) | 0.768 | 0.747 | -2.1 (0.1) |
| In-domain / few-shot | | | -1.4 / -2.7 |
| Mean over the shifts | 0.750 | 0.704 | -4.6 (0.6) |

Every seed and every shift loses, most noise 0.10 (-6.8) and blur radius 2 (-5.8). The curve stays
flat at about 0.74-0.75 from epoch 500 on, so longer training would not close the gap. The prediction
fails; the BatchNorm ResNet9 stays. Untested: whether a tuned learning rate changes this.

### 4.11 Six local crops (`--local-crops`, branch `local-crops`, 2026-12-02)

The SwAV paper uses 2 global and 6 local crops; we used 4. `--local-crops N` sets the number (default
4, unchanged byte for byte). With masking, the loss has 2 x (number of crops - 1) terms: 18 instead
of 14. 800 epochs take about 7 instead of 6 hours on an L40S.

Run `b128-e800-degrade0.3-mask0.3-local6`, seeds 0-2, paired with `b128-e800-degrade0.3-mask0.3`, with
the same prediction as in 4.9:

| Measure | `degrade0.3-mask0.3` | `local6` | Difference (SE) | Per seed |
|---|---:|---:|---:|---|
| Challenge score (clean) | 0.768 | 0.776 | +0.8 (0.6) | +1.8 / +0.9 / -0.3 |
| In-domain / few-shot | | | +1.0 (1.0) / +0.6 (0.7) | |
| Mean over the shifts | 0.750 | 0.749 | -0.1 (0.6) | +0.6 / -1.2 / +0.2 |
| JPEG quality 20 | 0.707 | 0.696 | -1.1 (1.1) | |

- The clean gain stays below the required 1 point and is not consistent (seed 2 loses); the shift
  mean is unchanged. The first condition of the prediction fails, the second holds.
- Seed 0 shows why one end point misleads: there the gain at epoch 800 is +1.8, but the
  `degrade0.3-mask0.3` seed drops by 1.1 between epochs 750 and 800; over epochs 550-750 the gain is
  +0.2 to +0.6. A small real gain of about half a point is plausible but not shown.
- The recipe keeps 4 local crops: 6 cost about 15-20% more time for no measurable gain.

### 4.12 Extra degraded crops (`--degraded-crops`, branch `degraded-views`, 2026-12-02 to 2026-12-03)

With `--degrade-probability 0.3` each crop is degraded at random, so for many images the targets of
the clean global crops are predicted by clean crops only. `--degraded-crops N` adds N crops per image
that are drawn like the global crops (96 pixels, 14-100% of the image) and are then always degraded
by noise, blur or a lower resolution (`Degrade` with probability 1). Like the local crops and the
masked copies they only predict the targets of the global crops; they produce no targets. With three
of them and the masked copies the loss has 2 x 10 = 20 terms. They get a backbone pass of their own
before the global crops, so the exported BatchNorm statistics still come from the global crops only.
The default (0) is unchanged byte for byte.

Run `b128-e800-degrade0.3-mask0.3-dview3`, seeds 0-2, paired with `b128-e800-degrade0.3-mask0.3`.
Since the change targets robustness, the prediction, fixed before the run, turns the earlier rule
around: useful if the shift mean at epoch 800 rises by at least 1 point and the challenge score
loses at most 1 point. Slurm was down when the run finished, so the models were scored on a laptop
CPU with the same scripts (which give the same scores as the cluster, 4.5 and 7).

| Measure | `degrade0.3-mask0.3` | `+ dview3` | Difference (SE) | Per seed |
|---|---:|---:|---:|---|
| **Mean over the shifts** | 0.750 | **0.763** | **+1.3 (0.4)** | +1.7 / +0.6 / +1.6 |
| **Challenge score (clean)** | 0.768 | **0.784** | **+1.6 (0.2)** | +1.8 / +1.8 / +1.2 |
| In-domain / few-shot | 0.771 / 0.765 | 0.790 / 0.777 | +1.9 (0.4) / +1.3 (0.1) | |
| EuroSAT in-domain / few-shot | 0.899 / 0.882 | 0.905 / 0.898 | +0.7 (0.5) / +1.6 (0.2) | |
| Galaxy10 in-domain / few-shot | 0.593 / 0.586 | 0.637 / 0.601 | +4.4 (1.9) / +1.5 (0.6) | |
| Imagenette in-domain / few-shot | 0.822 / 0.826 | 0.829 / 0.833 | +0.6 (1.3) / +0.7 (0.2) | |
| Noise 0.05 / 0.10 | 0.763 / 0.743 | 0.771 / 0.750 | +0.8 (0.2) / +0.7 (0.3) | |
| Blur radius 1 / 2 | 0.767 / 0.754 | 0.778 / 0.770 | +1.2 (0.5) / +1.7 (0.7) | |
| Downsampled to 48 / 32 px | 0.766 / 0.749 | 0.778 / 0.769 | +1.2 (0.7) / +2.0 (0.4) | |
| JPEG quality 20 (in no training) | 0.707 | 0.722 | +1.5 (0.1) | |

- The prediction holds: the shift mean rises by 1.3 points, and the challenge score rises instead
  of falling, by 1.6 points for the mean and at least 1.2 for every seed. Every shift gains, among
  them JPEG compression, which training never applies. The challenge score would also pass the rule
  of 4.9-4.11 (at least +1).
- Galaxy10, the weakest domain, gains most (+4.4 in-domain, +1.5 few-shot).
- Training curve (challenge score, mean of seeds 0-2): 0.762 at epoch 300, 0.774-0.784 from epoch 600
  on, highest at 800, so the end point is no outlier. For seed 0, the only seed whose
  `degrade0.3-mask0.3` curve we have at hand, the gain averages +0.8 over epochs 600-800.
- Cost: an epoch takes 45-49 seconds on an L40S instead of about 26; 800 epochs take 10-11.3 hours.
  Per unit of compute the run is not faster: at epoch 400, about the compute of 800 epochs of
  `degrade0.3-mask0.3`, it scores 0.766 against 0.768. The gain comes with the longer training.
- Open: whether it comes from the degradation or only from three more views per image. A control
  with three clean extra crops would tell; it was not run. Training longer alone did not help before
  (800 and 1600 epochs, section 4.2).
- With the zoom export (4.8), seed 0 scores 0.802 clean and 0.778 on the shift mean, against 0.789
  and 0.763 for `degrade0.3-mask0.3` seed 0 with the same export; `main.py` score 0.804. We uploaded
  this file on 2026-12-04. Prediction, fixed before the upload: 0.685-0.700; below 0.675 would argue
  against the run. It scored **0.7187**, 4.4 points above the previous best (0.6743) and 1.9 points
  above the top of the predicted range: the prediction held in direction but underestimated the
  size again, as for the readout in 4.7. The gain mixes the new weights with the zoom export
  (about +1.1 locally, 4.8); the leaderboard cannot separate them.
- This is the recipe we hand in: the `main.py` defaults are now 800 epochs, `--degrade-probability
  0.3`, `--mask-ratio 0.3`, `--degraded-crops 3` and the zoom export (`--no-zoom-average` turns it
  off).

## 5. Leaderboard uploads

Only the latest upload counts. All uploads so far come from one participant ID. `uploads.json` holds
one record per upload (file hash, both local scores, the leaderboard score once published);
`proxy_validation.py` writes it and prints the correlation of the local scores with the leaderboard.

| Date | Model | Local challenge score | Local `main.py` score | Leaderboard score |
|---|---|---:|---:|---:|
| 2026-11-11 | `b128-e100`, seed 2 | 0.623 | 0.647 | Not scored (replaced before the refresh) |
| 2026-11-12 | `b128-e200`, seed 4 | 0.698 | 0.680 | 0.5747 |
| 2026-11-13 | `b128-e800`, seed 5 | 0.761 | 0.744 | 0.6157 |
| 2026-11-14 | `b128-e800`, seed 5, kept model of epoch 100 | 0.592 | 0.616 | 0.5520 |
| 2026-11-16 | `b128-e1600`, seed 0 | 0.766 | 0.768 | 0.6233 |
| 2026-11-19 | `b128-e800-r18`, seed 0 (narrow ResNet18) | 0.755 | 0.765 | 0.6173 |
| 2026-11-20 | `b128-e800-degrade0.3`, seed 0 | 0.765 | 0.767 | 0.6397 |
| 2026-11-21 | `b128-e800-degrade0.3-mask0.3`, seed 0 | 0.767 | 0.765 | 0.6470 |
| 2026-11-30 | the same weights, exported with `--flip-average` | 0.779 | 0.777 | **0.6743** |
| 2026-12-04 | `b128-e800-degrade0.3-mask0.3-dview3`, seed 0, exported with `--zoom-average` (4.8, 4.12) | 0.802 | 0.804 | **0.7187** |

All files passed `test_submission.py` (13.3 MiB; the ResNet18 16.7 MiB). The 2026-11-12 seed was the best of six by local
score; the 2026-11-13 seed was the first to finish; from 2026-11-16 on we upload seed 0 by rule. The
epoch-100 model was uploaded on purpose as a weaker point, to spread the local scores for the
correlation.

Correlation over the scored uploads (`proxy_validation.py report`; slopes from a least-squares line):

| Local score | Uploads | Pearson | Spearman | Slope (leaderboard points per local point) |
|---|---:|---:|---:|---:|
| Challenge score | 4 (to 2026-11-16) | 0.957 | 1.000 | 0.40 |
| `main.py` score | 4 (to 2026-11-16) | 0.992 | 1.000 | 0.49 |
| Challenge score | 6 | 0.935 | 0.886 | 0.45 |
| `main.py` score | 6 | 0.970 | 0.943 | 0.52 |
| Challenge score | 7 | 0.917 | 0.929 | 0.49 |
| `main.py` score | 7 | 0.950 | 0.811 | 0.55 |
| Challenge score | 8 | 0.879 | 0.952 | 0.55 |
| `main.py` score | 8 | 0.911 | 0.874 | 0.62 |
| Challenge score | 9 | 0.845 | 0.967 | 0.67 |
| `main.py` score | 9 | 0.883 | 0.912 | 0.75 |

The shift mean (4.5) was measured for the uploads trained for 800 epochs or more:

| Upload | Clean challenge score | Shift mean | Leaderboard |
|---|---:|---:|---:|
| `b128-e800`, seed 5 | 0.761 | 0.644 | 0.6157 |
| `b128-e1600`, seed 0 | 0.766 | 0.642 | 0.6233 |
| `b128-e800-r18`, seed 0 | 0.755 | 0.657 | 0.6173 |
| `b128-e800-degrade0.3`, seed 0 | 0.765 | 0.733 | 0.6397 |
| `b128-e800-degrade0.3-mask0.3`, seed 0 | 0.767 | 0.747 | 0.6470 |
| the same, exported with `--flip-average` | 0.779 | 0.757 | 0.6743 |
| `b128-e800-degrade0.3-mask0.3-dview3`, seed 0, exported with `--zoom-average` | 0.802 | 0.778 | 0.7187 |

Over the first five, the shift mean correlates with the leaderboard far better than the clean score
(Pearson 0.96 against 0.71; Spearman 0.70 against 0.80). Its slope is small (about 0.26 leaderboard
points per shift-mean point), so the leaderboard does not consist of such shifts alone. With the
flip-averaged export as a sixth point both correlate about equally (Pearson 0.90 for the shift mean,
0.91 for the clean score; Spearman 0.83 and 0.89), because the readout raised the clean score more
than the shift mean. The sixth point shares its weights with the fifth. With the degraded-crops
upload as a seventh point, the clean score correlates better than the shift mean (Pearson 0.97
against 0.86; Spearman 0.93 and 0.89). Seven points are a hint, not proof.

- The local scores ranked the first four uploads in the leaderboard's order. The degradation upload
  breaks it: its local scores are about those of the 1600-epoch upload (slightly lower by both), but
  it scores 1.6 points higher on the leaderboard. (By challenge score the ResNet18 and the `b128-e800`
  seed 5 upload also swap places, within 0.2 leaderboard points.) A clean-image proxy cannot see the
  robustness the degradation adds; the shift mean (4.5) can, so it belongs next to the clean score
  when we choose a model.
- The leaderboard compresses differences: a local gain of 1 point is worth about 0.4-0.6 leaderboard
  points (slopes 0.40-0.62, depending on the score and the number of uploads). In absolute terms the local challenge scores are higher, by 4 points for the weakest upload
  and 12-15 points for the others. A likely reason: the leaderboard tests held-out images and new
  classes, our scorer tests images seen in training.
- Before the 2026-11-17 refresh we predicted 0.61-0.63 for the 1600-epoch upload from a line through
  the first three points; it scored 0.6233.
- For the ResNet18 upload the two lines predict different scores, fixed before the refresh: 0.612
  from the challenge score, 0.623 from the `main.py` score. It scored 0.6173, between the two.
- For the degradation upload both lines predicted 0.617-0.621; it scored 0.6397 (4.5).
- For the masked-views upload the lines predicted 0.618-0.624, the robustness reading about
  0.64-0.645; it scored 0.6470 (4.6).
- For the flip-averaged export we predicted 0.650-0.652; it scored 0.6743 (4.7). The last three
  uploads all scored 2-3 points above what the clean-score lines predicted.
- For the degraded-crops upload with the zoom export we predicted 0.685-0.700; it scored 0.7187
  (4.12). Again the leaderboard gain (+4.4) is larger than the local one would suggest (+2.3 clean,
  +2.1 shift mean against the flip-averaged upload).
- Nine points are still weak evidence. More points, for example from the group's other methods scored
  with the same `challenge_score.py` and `shift_score.py`, would make the check stronger.

## 6. Open points and next steps

1. **Encoder choice.** The narrow ResNet18 (branch `resnet18`) is done and tested; `main` keeps the
   ResNet9. By challenge score both are equal, by `main.py` score the ResNet18 is better; its
   upload scored 0.6173, below the 1600-epoch ResNet9 upload (0.6233), so the leaderboard gives no
   reason to switch. The group's DINO track describes the same layout; sharing the exact code with
   the group is still open.
2. **`main.py` defaults:** done (2026-12-03). Batch 128, 800 epochs, `--degrade-probability 0.3`
   (4.5), `--mask-ratio 0.3` (4.6), `--degraded-crops 3` (4.12) and the zoom export (4.8), which
   replaces `--flip-average` (4.7). Four local crops stay (4.11); epsilon stays at the paper's 0.05,
   since 0.03 makes no difference at 800 epochs. Not done: a run of the defaults exactly as handed in
   (no loader workers); the measured runs used `--num-workers 4`.
3. **Retrain budget:** unknown; treated as no constraint for now (decision 2026-11-12). 800 epochs take
   about 4.5 hours on an L40 or RTX A6000 and 8.5-9 hours on a Titan RTX. If the budget turns out to
   be tight, epsilon 0.03 reaches the same level in fewer epochs (0.746 at epoch 550). Masking makes
   each epoch about 1.7 times as long: 800 epochs took 6 hours on an L40S, and 400 epochs 5.7 hours
   on a Titan RTX.
4. **Proxy:** our scorer tests images seen in training. A held-out-image variant (pretrain on 5/6 of
   the images, probe on the rest, rotating over 6 folds instead of 6 seeds) would match the
   leaderboard better at the same cost. New classes cannot be simulated: 90% of the images have no
   label, so we cannot remove a class from training. The degradation and masked-views uploads showed
   that the clean score misses robustness the leaderboard rewards; we read the shift mean next to it,
   and among models with the same clean score it is the better guide (section 5).
5. **Galaxy10** is still the weakest domain and a third of the score (0.582 in-domain, 0.548 few-shot
   at 800 epochs). Neither the larger encoder nor larger local crops help it; the larger crops hurt its
   few-shot part. The degradation is the first change that helps it (+2.7 in-domain, +3.4 few-shot);
   the masked views take back part of the in-domain gain (-1.7, SE 0.9).
6. **Group:** one shared encoder, one scorer and one `main.py`; agree on the final model and on who
   uploads, since only the latest upload counts. The best model must be uploaded again last.
7. **Robustness:** shift score and degradation are done and merged into `main` (4.5); extra crops
   that are always degraded help further (4.12). Open: the control with clean extra crops, and
   whether other strengths or kinds of degradation help.
8. **Readout:** `--flip-average` helps locally and on the leaderboard (+2.7 with the same weights,
   4.7); `--zoom-average` adds about one more local point (4.8). It reached the leaderboard only
   together with the degraded crops (4.12), so its share of a leaderboard gain cannot be separated.
9. **Masked views (branch `masking`):** done for ratio 0.3 (4.6); the patch-level Sinkhorn targets
   hurt (4.9). Open: the control with two unmasked extra copies and other ratios.
10. **Step-matched batch control:** open. Batch 32 for 200 epochs makes as many optimiser steps as
   batch 128 for 800.

## 7. Practical notes on Hydra

- `sbatch cluster/train_seeds.sh NAME [main.py options]` trains seeds 0-5 as a job array with one GPU
  per seed (4 CPUs, 16 GB RAM, `--num-workers 4`, an evaluation every 5 epochs) and writes
  `runs/hydra-NAME-sSEED/`. `sbatch cluster/score_models.sh NAME` then scores the six models in one CPU
  job (`NAME curve`: every kept model; `NAME shifts`: the shift score of the final models, about 10
  minutes), and `uv run cluster/summarize.py` prints mean, standard
  deviation, minimum and maximum per configuration (`--curve NAME`: per evaluated epoch).
- GPUs for batch 128: Titan RTX (24 GB, about 38 s per epoch), L40 (about 17 s), RTX A6000 (about
  20 s); the L40, L40S and A6000 are often fully booked. The RTX 2080 Ti (11 GB) runs out of memory
  at batch 128; the GTX 1080 and 1080 Ti are not supported by the installed PyTorch. Check free GPUs
  with `sinfo -p gpus -N -O "NodeList:10,Gres:45,GresUsed:55,StateCompact:8"` and pass `--gres=...`
  on the command line; split the seeds over GPU types with `--array` if needed.
- Long runs need `--time` (30 hours for 800 epochs, 40 for 1600). Some runs slowed to 2-4 times
  their usual time per epoch on node `gpu2001` and repeatedly for array task 0; `--exclude=gpu2001`
  avoids the node. `main.py` cannot resume, so a slow run has to finish or restart from epoch 0.
- A job pending with `Reason=Priority` waits for higher-priority jobs, even when a GPU is idle.
- With `--degrade-probability 0.3 --mask-ratio 0.3`, an epoch takes about 26 s on an L40S and 50 s on
  a Titan RTX. On `gpu1907` one of three runs was about twice as slow, twice (degradation and
  masking); `--exclude=gpu1907` avoids it as well.
- With `--degrade-probability`, an epoch takes about 21 s on an RTX A6000, 17 s on an L40 and 40 s
  on a Titan RTX (one seed on `gpu1907` ran at 71 s). When Slurm itself is down ("Unexpected message
  received" on every login node, 2026-11-20), `shift_score.py` and `challenge_score.py` also run on a
  laptop CPU from copies of the `model.onnx` files and give the same scores.
- `challenge_score.py` and the evaluations during training use only the job's CPUs (`evaluate.py`
  upstream starts one thread per node CPU). Scoring six final models takes about 3 minutes, a full
  curve 15-30 minutes.

## Appendix: challenge score per seed (first wave)

| Configuration | s0 | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|---:|
| `b128-e200` | 0.669 | 0.680 | 0.684 | 0.686 | 0.698 | 0.682 |
| `b128-e100` | 0.621 | 0.614 | 0.623 | 0.606 | 0.599 | 0.609 |
| `e200` | 0.588 | 0.593 | 0.583 | 0.601 | 0.578* | 0.606 |
| `e100` | 0.559 | 0.557 | 0.546 | 0.552 | 0.525 | 0.548 |
| `b128-e30` | 0.502 | 0.530 | 0.520 | 0.510 | 0.509 | 0.495 |
| `b256-e30` | 0.490 | 0.490 | 0.523 | 0.496 | 0.499 | 0.494 |
| `baseline-e30` | 0.487 | 0.500 | 0.489 | 0.509 | 0.497 | 0.503 |
| `k100-e30` | 0.489 | 0.478 | 0.506 | 0.505 | 0.489 | 0.480 |
| `b128-lr1e-3-e30` | 0.494 | 0.487 | 0.477 | 0.484 | 0.492 | 0.499 |
| `k1000-e30` | 0.477 | 0.495 | 0.473 | 0.519 | 0.478 | 0.481 |
| `blur-e30` | 0.474 | 0.483 | 0.484 | 0.492 | 0.491 | 0.477 |
| `jitter-e30` | 0.479 | 0.462 | 0.481 | 0.467 | 0.470 | 0.488 |

\* Restarted on another node after the first attempt ran slowly (same seed and settings).

Per-seed scores of the second wave are in `runs/hydra-challenge-scores-NAME.json` on Hydra.
