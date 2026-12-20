# Background: dataset analysis, challenges, baselines and the plan

This is the project plan as the README stated it before the main experiments: what the data looks like, what makes the task hard, the three baselines (first runs, on Apple Silicon) and the planned modifications M1–M7. What came of the plan is in the README ([Ablation study](../README.md#ablation-study)) and, with every decision, in [results.md](results.md).

## Dataset analysis

Full analysis: [report/main.pdf](../report/main.pdf) (Section 2). Script: [scripts/analyze_dataset.py](../scripts/analyze_dataset.py). Numbers: [docs/dataset_stats.json](dataset_stats.json).

Key findings:

- **Clean data.** Checksums pass, mask values are only {0, 1, 2, 3, 255}, and no patient appears in more than one split.
- **Strong class imbalance.** Other 62.9%, Invasive 33.0%, In situ 3.3%, Normal gland 0.8% of valid pixels. The shares are the same across splits.
- **Few rare-class cases.** In situ appears in 271 training patches and Normal gland in 127. In Test, In situ comes from only 5 patients, so its score will be noisy.
- **Source shift.** TCGA (73% of patches) is stained darker and has almost no Normal gland. Normal glands come mostly from the paler RUMC and JB slides.
- **Ignored areas contain tissue.** Exclude pixels labeled 255 from the loss; do not treat them as background. When stitching ROIs, fill missing grid cells and padding with 255.

![Class pixel share per split](figures/class_pixel_share.png)

## Key challenges

Ranked by how much they limit the score. The planned modifications below refer to these IDs.

| ID | Challenge | Evidence | What it means for us |
|----|-----------|----------|----------------------|
| C1 | **Strong class imbalance** | In situ is 3.3% and Normal gland 0.8% of valid pixels (Other : Normal gland ≈ 78 : 1). Only 271 and 127 training patches contain them. B1 scores IoU 0 on both. | With plain cross-entropy the model predicts only Other and Invasive. The two rare classes decide most of the mIoU gap. |
| C2 | **In situ vs. invasive tumor needs context** | Both look alike at cell level; the difference is whether tumor cells stay inside a duct. A 512 px patch covers about 250 µm, often less than one duct. B1 labels most In situ pixels as Invasive. HookNet reports DCIS F1 0.47 at 0.5 µm/px and 0.84 with low-magnification context. | Needs a larger receptive field or multi-resolution input. |
| C3 | **Stain and source shift** | TCGA (73% of patches) is stained about twice as dark as RUMC. Normal gland is 0.1% of TCGA pixels but 2–4% of RUMC and JB pixels. | The model may learn "pale = Normal gland". Needs color augmentation and per-source evaluation. |
| C4 | **Noisy scores for rare classes** | In Test, In situ comes from only 5 patients, and one ROI holds 38% of its pixels. In Validation, each rare class comes from 7 patients. | Small differences between runs may be noise. Report this limit; use more than one seed when comparing. |
| C5 | **Ignored regions and ROI stitching** | Pixels labeled 255 still contain tissue. 1,798 patches have padding, and 527 grid cells (44 ROIs) have no patch. | Exclude 255 from loss and metrics; never map it to Other. Fill missing cells and padding with 255 when stitching. |
| C6 | **Coarse annotations** | Masks come from polygon annotations merged into 4 classes, without pixel-level review. "Other" may include unlabeled content. | Boundary pixels cap the achievable IoU, especially for small rare-class regions. |

## Baselines

We train three baselines with the same data, loss, and schedule. They have a similar size (22–25M parameters), so differences between them come from the architecture. Each one uses context in a different way, which matters for telling carcinoma in situ apart from invasive tumor.

| ID | Architecture | Encoder (ImageNet) | Params | How it uses context | Config |
|----|--------------|--------------------|-------:|---------------------|--------|
| B1 | U-Net | ResNet34 | 24.4M | Skip connections at every scale; keeps fine boundaries | [b1_unet_r34.yaml](../configs/b1_unet_r34.yaml) |
| B2 | DeepLabV3+ | ResNet34 | 22.4M | ASPP with dilation 12/24/36 plus global pooling; wider receptive field | [b2_deeplabv3plus_r34.yaml](../configs/b2_deeplabv3plus_r34.yaml) |
| B3 | SegFormer | MiT-B2 | 24.7M | Hierarchical Transformer with global self-attention | [b3_segformer_mitb2.yaml](../configs/b3_segformer_mitb2.yaml) |

Shared setup:

| Item | Setting |
|------|---------|
| Input | 512×512 RGB patch at native resolution (about 0.49 µm/px), ImageNet mean/std |
| Augmentation | Random horizontal and vertical flips, 90° rotations (no interpolation, masks stay exact) |
| Sampling | Uniform random |
| Loss | Cross-entropy with `ignore_index=255`, no class weights |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| Schedule | 200-step linear warmup, then cosine decay to 0; 10 epochs, batch size 8 |
| Model selection | Best Validation mIoU over epochs |
| Metrics | Per-class IoU and Dice from a confusion matrix summed over the whole split, 255 excluded; mIoU is the main score (see [Evaluation protocol](../README.md#evaluation-protocol)) |
| Seed | 42 (one run per baseline) |
| Hardware | Apple Silicon (PyTorch MPS); 26 min for B1 and B2, 46 min for B3 |

Baselines deliberately skip class balancing and color augmentation, so each planned modification can be measured against them.

### Initial results (Validation)

| ID | Best epoch | mIoU | mDice | Pixel acc | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|----|-----------:|-----:|------:|----------:|----------:|-------------:|------------:|-----------------:|
| B1 U-Net R34 | 10 | 0.352 | 0.413 | 0.821 | 0.783 | 0.623 | 0.003 | 0.000 |
| B2 DeepLabV3+ R34 | 9 | 0.437 | 0.556 | 0.807 | 0.775 | 0.601 | 0.081 | 0.290 |
| B3 SegFormer MiT-B2 | 8 | **0.483** | **0.610** | **0.828** | **0.790** | **0.644** | **0.141** | **0.358** |

- **B3 is the best baseline.** The planned modifications start from B3.
- **The gap comes from the rare classes.** Other and Invasive tumor score about the same in all three models. In situ and Normal gland go from almost 0 in B1 to 0.14 and 0.36 in B3.
- **In situ is the hardest class (C2).** Even B3 labels 58% of In situ pixels as Invasive tumor and gets only 20% right.
- **B1 never predicts Normal gland.** B2 and B3 use the same loss and data and do predict it, so the architecture matters, not only the class imbalance.
- **Scores are noisy (C4).** B3's mIoU moves by 0.02–0.03 between neighboring epochs, and only one seed was run. The B2–B3 gap (0.05) needs more seeds to confirm. The gap to B1 is clearly larger than the noise.

## Planned modifications

Each modification changes one thing from the best baseline and is compared on Validation only.

| ID | Modification | Challenge | References |
|----|--------------|--------------------|------------|
| M1 | Class-weighted patch sampling (oversample patches with In situ or Normal gland) | C1 | [Biototem](https://github.com/biototem/TIGER_challenge_2022), [Buda et al. 2018](https://arxiv.org/abs/1710.05381) |
| M2 | Loss: CE + Dice, or CE + Lovász-Softmax | C1 | [Lovász-Softmax](https://arxiv.org/abs/1705.08790), [TIAger](https://arxiv.org/abs/2311.06185) |
| M3 | HED stain augmentation (no stain normalization) | C3 | [Tellez et al. 2019](https://arxiv.org/abs/1902.06543), [RandStainNA](https://arxiv.org/abs/2206.12694) |
| M4 | Stronger encoder or decoder: EfficientNet U-Net, UPerNet | Overall mIoU | [TIAger code](https://github.com/adamshephard/TIAger), [UPerNet](https://arxiv.org/abs/1807.10221) |
| M5 | Multi-resolution context from neighboring patches (HookNet-style) | C2 | [HookNet](https://arxiv.org/abs/2006.12230) |
| M6 | Inference: overlapping sliding window, flip/rotation TTA, ensemble | C5, final model | [TIAger](https://arxiv.org/abs/2206.11943) |
| M7 (optional) | Pathology foundation model encoder (for example Phikon-v2) with a CNN decoder | Overall mIoU | [Phikon-v2](https://arxiv.org/abs/2409.09173), [PFM-DenseBench](https://arxiv.org/abs/2602.03887) |

Order: run the three baselines, then M1–M3 (cheap and independent), then M4 or M5, and apply M6 to the final model. M5 depends on whether neighboring patches may be combined; we will check with the TAs.

Outcome (details in [Results](../README.md#ablation-study)): M4 and M7 gave the large gains, and the final model uses two pathology foundation model encoders with UPerNet decoders. M1–M3 did not beat seed noise for the foundation models. M5 helped only SegFormer at half resolution until week 6, when 1024 px crops plus an In situ vs Invasive loss, used only to split the tumour into In situ and Invasive, raised In situ IoU in the final model. M6 is part of the final model: TTA and ensembling since week 2, and since week 7 (`ens_w7`) overlapping sliding windows for the two base members.
