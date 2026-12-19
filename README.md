# B8: ConvMixer Reproduction

Reproduction and experimental analysis of **Patches Are All You Need?** on CIFAR-10. We aim to reproduce the original ConvMixer results, compare the model with ResNet and ViT, and investigate the effects of data augmentation and patch size

DL, HSE, 2026

## 1. Project Links
- **Paper:** [Patches Are All You Need?](https://arxiv.org/abs/2201.09792)
- **Original implementation:** [locuslab/convmixer](https://github.com/locuslab/convmixer)
- **CIFAR-10 implementation:** [locuslab/convmixer-cifar10](https://github.com/locuslab/convmixer-cifar10)
- **Dataset:** CIFAR-10
- **GitHub repository:** [SSHwizard07/dl-b8-convmixer](https://github.com/SSHwizard07/dl-b8-convmixer)
- **Colab:** [Open the experiment notebook](https://colab.research.google.com/github/SSHwizard07/dl-b8-convmixer/blob/main/dl_b8_baseline.ipynb)
- **Pre-registration PDF:** [preregistration.pdf](preregistration.pdf)
- **Decision journal:** [DECISIONS.md](DECISIONS.md)
- **Original baseline log:** [logs/r0-baseline.txt](https://github.com/SSHwizard07/dl-b8-convmixer/blob/main/logs/r0-baseline.txt)
- **Experiment tracking:** [dl-b8-convmixer/logs](https://github.com/SSHwizard07/dl-b8-convmixer/tree/main/logs)

## 2. Original Baseline (R0 / As is)

ConvMixer-256/8, CIFAR-10, 25 epochs, NVIDIA T4 

Train accuracy - 94.33%  | Test accuracy - 92.74%  
Reference accuracy - 92.60%  | Training time  - 21 min 

<table>
  <tr>
    <th align="center">Train & Test Accuracy</th>
    <th align="center">Learning Rate Schedule</th>
  </tr>
  <tr>
    <td width="50%">
      <img src="results/accuracy.png" width="100%">
    </td>
    <td width="50%">
      <img src="results/learning_rate.png" width="100%">
    </td>
  </tr>
</table>

### Fixed-seed baseline

ConvMixer-256/8 reached **92.38% mean test accuracy** at epoch 25 (sample standard deviation **0.12 percentage points**). The mean is 0.22 percentage points below the 92.60% reference and falls within the [preregistered](preregistration.pdf) range of 92.0–93.0%. The original R0 run is excluded from this average.

| Seed | Train accuracy | Test accuracy | Mean seconds per epoch |
|---|---:|---:|---:|
| [0](logs/convmixer_s0_4fb09904.txt) | 94.41% | 92.38% | 67.68 |
| [1](logs/convmixer_s1_38c946a5.txt) | 94.37% | 92.26% | 67.77 |
| [2](logs/convmixer_s2_f9146fcf.txt) | 94.23% | 92.49% | 67.79 |

![Test accuracy over 25 epochs for seeds 0, 1 and 2](results/seed_accuracy.png)

To repeat the three runs with the original training settings, run the following in a shell from the repository root.

```bash
for seed in 0 1 2; do
    python run.py --run-name "convmixer_s${seed}" --seed="${seed}"
done
```

## 3. Environment & Compute

### Local patch size × depth sweep (Apple Silicon)

The [local configuration](configs/patch_depth_mps.json) pairs patch sizes 2, 4 and 8 with depths 4, 8 and 16. All nine configurations train on Apple M3 Max (30 GPU cores, 36 GB unified memory, macOS 27.0.1) using MPS and FP32. This includes a fresh run for patch size 2 and depth 8. The T4 seed 0 score remains part of the separate three-seed baseline.

On a new Mac, use Python 3.11.9 and install the [local package versions](requirements.txt) once.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

From the repository root, preview the commands or start the sweep.

```bash
.venv/bin/python run_patch_depth.py --dry-run
caffeinate -i .venv/bin/python run_patch_depth.py
```

Keep the lid open. CIFAR-10 is cached under `data/`. Each run uses seed 0, 25 epochs, batch size 512, width 256, kernel size 5 and the training settings in `run.py`. The primary metric is test accuracy at epoch 25. Compare it with MACs per image. Keep the T4 speed comparison separate.

Each configuration writes `logs/mps_patch<P>_depth<D>_s0_<id>.txt` and metrics in the local MLflow experiment `convmixer-patch-depth-mps` in `mlflow.db`. Repeat the same command after an interruption. Completed configurations with matching parameters, a log and all 25 test accuracy measurements are skipped. An interrupted configuration restarts at epoch 1. No model checkpoints are saved.

See the [decision journal](DECISIONS.md) and [report draft](report/patch_depth.md) for the change in hardware and its implications.

### Colab baseline and original T4 workflow

- Environment: Google Colab, NVIDIA Tesla T4 (15 GB VRAM)
- Framework: PyTorch, torchvision
- Experiment tracking: MLflow (local SQLite)
- Dataset: CIFAR-10
- Baseline: ConvMixer-256/8, 25 epochs, batch size 512
- Training time: 21 minutes for the original R0, about 28 minutes per run in the fixed-seed session

The [Colab notebook](dl_b8_baseline.ipynb) calls `run.py`. Select a T4 GPU, choose one experiment in the first code cell, then run all cells. Its original `patch_depth` mode trains eight configurations and reuses the T4 seed 0 baseline. Use the local script above for the nine-run MPS sweep. Keep results from the two environments separate.

## 4. Fixes & Experiments

Fixes: 
- R0 used the original `train.py`. Later runs use the optional `--seed` flag. PyTorch AMP deprecation warnings do not affect execution.

Completed:
- Original ConvMixer baseline: 92.74% test accuracy
- Fixed-seed baseline: 92.38% mean test accuracy across three runs
- Training logs and accuracy / LR plots

Planned:
- Compare ConvMixer with ResNet and ViT at similar parameter counts
- Evaluate the impact of RandAugment
- Compare computational cost (FLOPs and training time)
- Investigate patch size and network depth

The main comparisons use seeds 0, 1 and 2. The patch size × depth sweep uses one seed.

## 5. Team

| Member                    | Responsibilities |
|---------------------------|------------------|
| Цивлин А (SSHwizard07)    | Environment, R0 baseline, ConvMixer runs, compute analysis, patch size × depth |
| Широкая А (annashirokaia) | Pre-registration, ResNet and ViT baselines, augmentation experiments |
