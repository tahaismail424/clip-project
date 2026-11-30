# CSCE 633 project handoff — Improving CLIP Training

## Assignment and scope

The [Fall 2026 project brief](CSCE_633_26F_Project-1.pdf) asks for a method that improves optimization of the global image–text contrastive objective and downstream performance. It fixes the training set to the provided 100,000-pair CC3M subset, the encoders to ResNet-50 and DistilBERT, the batch size to 128, and training to **30 epochs**. It requires comparisons across at least two optimizers and three loss functions, validation results, and submission of training code and a trained model. The presentation is a 10-minute video. The report is at least five pages and must describe each team member's contribution.

MS COCO validation supplies paired images and captions for retrieval. ImageNet validation supplies class labels for zero-shot classification. The assignment uses separately held-out COCO and ImageNet subsets for official model ranking. All scores below are local **validation** scores. The 60-epoch runs are supplemental tests of the training trajectory.

## What this repository contributes

- **Main contribution — MoCo-inspired image–text memory banking.** The student image and text encoders produce normalized queries. A second copy of both encoders tracks the student parameters by exponential moving average, `teacher = m * teacher + (1 - m) * student`. Model buffers are copied from the student. The teacher produces detached keys and writes them into dataset-indexed image and text banks. A full pass initializes the banks. Each subsequent minibatch overwrites its own row IDs before the loss is computed. For each image query, the loss scores all caption keys and targets the matching row. The text-to-image direction is symmetric. This gives each query fresh positives and up to 99,999 negative candidates while avoiding a full-dataset forward/backward pass per update. The implemented bank is dataset-indexed and uses all stored keys. Original MoCo employs a FIFO queue.
- **Baselines and ablations.** The repo trains the supplied minibatch CLIP and SogCLR baselines, sweeps six EMA momenta, and evaluates all epoch-30 sweep checkpoints on both downstream tasks. The main runs use AdamW (base LR `2e-4`, configured weight decay `0.02`), cosine decay, AMP, seed 42, and a fixed temperature of `0.01`. SogCLR uses `gamma=0.8`. The longer runs repeat the three main methods with fresh 60-epoch cosine schedules.
- **Exploratory work.** The repo also contains a non-EMA indexed bank with optional periodic refresh (`--memory-bank`) and a blocked full-dataset contrastive gradient path (`--global-anchor`). The latter caches embeddings, computes the loss gradient in blocks, then re-encodes batches to backpropagate those gradients. It was exercised with AdamW and L-BFGS, including an AdamW learning-rate sweep and small gradient checks. These exploratory runs use different update budgets and have partial logs. The matched COCO/ImageNet tables below cover CLIP, SogCLR, and the EMA bank. See [training code](csce689_iSogCLR/bimodal_exps/clip.py), [losses](csce689_iSogCLR/bimodal_exps/models/losses.py), [gradient check](tests/gradcheck.py), [global-anchor launcher](csce689_iSogCLR/ga.slurm), and [non-EMA bank launcher](csce689_iSogCLR/bank.slurm).

Start with `momentum_update`, `moco_train_epoch`, and `moco_bank_clip_loss` for a method diagram. The [MoCo launcher](csce689_iSogCLR/moco.slurm) uses `--moco` and accepts a `--bank-momentum` override. The headline run uses `0.98`.

## Metrics

- **I→T Recall@1 (`val_txt_r1`)** is the percentage of COCO image queries whose highest-ranked caption is one of their annotated captions.
- **T→I Recall@1 (`val_img_r1`)** is the percentage of COCO caption queries whose highest-ranked image is their paired image.
- **COCO mean R@1** averages those two values. The separate logged **`val_r_mean`** averages Recall@1, @5, and @10 in both directions. The trainer uses that six-term metric to choose `checkpoint_best.pth`.
- **ImageNet top-1 (`zeroshot_top1`)** is the percentage of validation images whose highest-scoring prompt-based class is correct. The evaluator averages normalized text prompt embeddings per class and uses cosine similarity.
- **Overall** is the assignment metric applied to validation data: `(I→T R@1 + T→I R@1 + ImageNet top-1) / 3`. It has three equally weighted terms. See `itm_eval` and `zeroshot_transfer` in [clip.py](csce689_iSogCLR/bimodal_exps/clip.py).

## Main results — final epoch-30 checkpoint

All metrics are percentages.

| Method | I→T R@1 | T→I R@1 | COCO mean R@1 | COCO `val_r_mean` | ImageNet top-1 | Overall |
|---|---:|---:|---:|---:|---:|---:|
| CLIP | 12.020 | 8.817 | 10.418 | 25.731 | 21.148 | 13.995 |
| SogCLR | 12.620 | 10.436 | 11.528 | 27.569 | 24.164 | 15.740 |
| EMA bank, `m=0.98` | 10.660 | 7.361 | 9.011 | 22.835 | 24.038 | 14.020 |

SogCLR led on both retrieval directions, ImageNet top-1, and the overall score. The `0.98` bank was within **0.126 percentage points** of SogCLR on ImageNet and **2.890 points** above CLIP, while its mean R@1 trailed both. Its overall edge over CLIP was **0.025 points** in these runs. The compared runs use a single seed.

### Momentum sweep — epoch 30

| Bank momentum | COCO mean R@1 (%) | ImageNet top-1 (%) | Overall (%) |
|---|---:|---:|---:|
| 0.900 | 8.581 | 19.898 | 12.353 |
| 0.950 | 8.887 | 21.672 | 13.148 |
| 0.980 | 9.011 | 24.038 | 14.020 |
| 0.990 | 9.117 | 22.944 | 13.726 |
| 0.995 | 8.775 | 22.632 | 13.394 |
| 0.999 | 7.727 | 21.882 | 12.445 |

`0.98` gave the highest top-1 and overall score within the sweep. `0.99` gave the highest mean R@1 within the sweep.

## Supplemental results — 60-epoch schedule

Each cell shows **final checkpoint → saved best checkpoint**. Best epoch is one-based and selected by COCO `val_r_mean`. Both sets of checkpoint evaluations used the same scoring definitions. Final evaluations ran on A40 GPUs and best-checkpoint evaluations on A30 GPUs, so tiny differences for the same SogCLR epoch are visible.

| Method | Best epoch | COCO mean R@1 (%) | ImageNet top-1 (%) | Overall (%) |
|---|---:|---:|---:|---:|
| CLIP | 58 | 10.180 → 10.250 | 22.150 → 22.074 | 14.170 → 14.192 |
| SogCLR | 60 | 11.060 → 11.056 | 23.932 → 23.938 | 15.351 → 15.350 |
| EMA bank, `m=0.98` | 14 | 8.403 → 8.869 | 21.594 → 21.456 | 12.800 → 13.065 |

The EMA bank trailed both baselines at either checkpoint. From epochs 11–15 to 46–50 of the 60-epoch bank run, mean training loss fell from **0.592 to 0.112**, while mean COCO R@1 stayed around **8.14% and 8.13%**. Training loss scales differ across methods. The 30-epoch and 60-epoch comparisons use separately sized cosine schedules, so the runs alone cannot isolate the effect of extra epochs.

## Plateau analysis and proposed changes

1. **Old negative keys.** With about 781 minibatches per epoch, many keys can be hundreds of steps old even though the EMA updates each step. At `m=0.98`, the EMA weight of a parameter contribution halves in roughly 34 steps. That timescale describes the encoder weights, while stored keys retain their original embeddings until refreshed. A useful ablation would compare a recent FIFO queue with the same number of uniformly sampled full-bank negatives. For example, 8,192 keys at batch size 128 retain roughly 64 batches. Keep a fresh paired key for every query and measure stored-versus-fresh embedding cosine similarity by key age. The existing logs do not measure that drift. [Original MoCo paper](https://arxiv.org/abs/1911.05722)
2. **Exact-caption conflicts.** Using the training preprocessing (`pre_caption(caption, 30)`) on the [CC3M annotations](data/clip_train/cc3m_train_subset.json), **10,447 of 100,000 image queries (10.447%)** have at least one same-caption row elsewhere in the full bank. Under uniform sampling without replacement, the expected fraction of queries with a same-caption batchmate is **0.188% at batch size 128**. This is a per-query exposure estimate. An exact duplicate receives a different row ID but the same text input, so the one-positive target can treat it as a negative. In-batch CLIP and SogCLR can encounter the same conflict. A follow-up could mask duplicate caption negatives across methods or test soft targets. The observed collision rate does not establish its impact on downstream metrics. [Caption preprocessing](csce689_iSogCLR/bimodal_exps/dataset/utils.py) · [ALBEF paper](https://arxiv.org/abs/2107.07651)

The queue, duplicate masking, and soft targets are proposed experiments. See the [report discussion](report/template.tex) for the write-up.

## Sources and slide assets

Data paths below are relative to `csce689_iSogCLR/output/`. The training directories contain `args.json` and the per-epoch `coco_log.txt`. Evaluation directories contain `coco_log.txt` and `zeroshot_imagenet_log.txt`.

| Method | Training directory at 30 epochs | Final evaluation directory |
|---|---|---|
| CLIP | `smoke_clip_cc3m_g0.8_e30/` | `eval_clip_checkpoint_30/` |
| SogCLR | `smoke_sogclr_cc3m_g0.8_e30/` | `eval_sogclr_checkpoint_30/` |
| EMA bank, `m=0.98` | `moco_full_amp_e30_m098/` | `eval_moco_full_amp_e30_m098_checkpoint_30/` |

Other sweep values follow `moco_full_amp_e30_m{090,095,099,0995}/` and `eval_<training directory name>_checkpoint_30/`. The `0.999` run uses the unsuffixed `moco_full_amp_e30/`. Supplemental run directories are `clip_cc3m_e60/`, `sogclr_cc3m_e60/`, and `moco_cc3m_e60_m098/`, each with `eval_checkpoint_60/` and `eval_checkpoint_best/`. The corresponding Slurm job IDs were `3284818–3284820` for training and final evaluation and `3285041–3285043` for best-checkpoint evaluation. The output directory and Slurm logs are local artifacts ignored by the training submodule, so a fresh clone may require access to the original workspace to rerun the analysis.

- [meeting_results.ipynb](plotting/meeting_results.ipynb) loads the training and evaluation logs and contains the exact-caption analysis.
- [training_val_loss.png](training_val_loss.png) shows the 30-epoch training loss and validation COCO mean Recall@1 curves for all three methods.
- [performance_per_momentum.png](performance_per_momentum.png) shows the 30-epoch sweep with horizontal CLIP and SogCLR references.
- [duplicate_rate.png](duplicate_rate.png) compares the in-batch exact-caption exposure curve with the full-bank exposure.

For a 10-minute deck, a useful sequence is **global contrastive objective → EMA bank mechanism → 30-epoch comparison and momentum sweep → supplemental plateau → duplicate-caption exposure and proposed ablations**. The empirical conclusion is that the bank made full-dataset negatives available and stayed competitive on 30-epoch classification, while SogCLR had the strongest overall validation results.
