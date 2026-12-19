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

- Environment: Google Colab, NVIDIA Tesla T4 (15 GB VRAM)
- Framework: PyTorch, torchvision
- Experiment tracking: MLflow (local SQLite)
- Dataset: CIFAR-10
- Baseline: ConvMixer-256/8, 25 epochs, batch size 512
- Training time: 21 minutes for the original R0, about 28 minutes per run in the fixed-seed session

The [Colab notebook](dl_b8_baseline.ipynb) calls `run.py`. Select a T4 GPU, choose one experiment in the first code cell, then run all cells. The default `patch_depth` mode trains eight configurations and reuses the seed 0 baseline for patch size 2 and depth 8. The notebook downloads `patch_depth.zip` at the end. Enable `save_to_drive` to back up the archive after each completed run.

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
