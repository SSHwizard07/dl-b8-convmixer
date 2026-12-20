# B8: ConvMixer Reproduction

We reproduced the authors’ 25-epoch ConvMixer baseline on CIFAR-10 and tested how much accuracy we lose when we use larger patches.

DL, HSE, 2026

## 1. Project Links

- **Paper:** [Patches Are All You Need?](https://arxiv.org/abs/2201.09792)
- **Code:** [Original ConvMixer](https://github.com/locuslab/convmixer) | [CIFAR-10 implementation](https://github.com/locuslab/convmixer-cifar10)
- **Project:** [Pre-registration](preregistration.pdf) | [Decision journal](DECISIONS.md)
- **Results:** [Training logs](logs/) | [All 16 runs (CSV)](results/summary.csv)
- **Notebook:** [Open in Colab](https://colab.research.google.com/github/SSHwizard07/dl-b8-convmixer/blob/main/notebooks/colab.ipynb) | [View on GitHub](notebooks/colab.ipynb)

## 2. Original Baseline (R0)

We ran the authors’ CIFAR-10 code with the settings from their README. ConvMixer-256/8 trained for 25 epochs on a single NVIDIA T4.

| Train accuracy | Test accuracy | Reference | Training time |
|:---:|:---:|:---:|:---:|
| 94.33% | **92.74%** | 92.60% | 21 min |

![Training and test accuracy alongside the learning rate over 25 epochs](results/r0.png)

### Results across three seeds (W3)

The [first run](logs/original/r0-baseline.txt) had no fixed seed. We repeated it with seeds 0, 1 and 2 on the T4, then ran the same three seeds on an M3 Max. We used the test accuracy at the end of epoch 25 throughout.

| Hardware | Mean test accuracy | Sample standard deviation |
|---|---:|---:|
| [NVIDIA T4](logs/baseline_cuda/) | **92.38%** | 0.12 pp |
| [Apple M3 Max](logs/baseline_mps/) | **92.29%** | 0.12 pp |

![Each row compares the T4 and M3 Max for the same seed. The last row shows the means.](results/baseline_comparison.png)

We set a target of 92% to 93% before training. Both averages fall within that range. The T4 mean was 0.22 percentage points below the reference.

## 3. Environment & Compute

| | Google Colab | Local |
|---|---|---|
| GPU | NVIDIA T4, 15 GB | Apple M3 Max, 30 GPU cores, 36 GB unified memory |
| PyTorch | 2.11.0+cu130 for R0 | 2.15.0 |
| Precision | CUDA with AMP | MPS with FP32 |
| Time per seeded run | About 28 min | 21 to 29 min |

Both setups used a batch size of 512. We finished the full patch size experiment on the Mac in about two hours after reaching the Colab GPU limit. We’ll measure speed for all three architectures on the same T4.

<details>
<summary><b>Rebuild the plots and results table</b></summary>

The [pinned versions](requirements.txt) match our local Python 3.11.9 environment. From the repository root, run these commands on CPU using the included logs. No training or dataset download is needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python compute.py
python plot.py
```

The CSV links each result to its log. Times include evaluation and exclude process startup. We kept both slow epochs in the [MPS seed 2 run](logs/baseline_mps/mps_convmixer_s2_1b5f4fa7.txt).

</details>

<details>
<summary><b>Run the experiments on T4 or Apple Silicon</b></summary>

In [Colab](notebooks/colab.ipynb), select a T4 and choose `r0` or `convmixer_seeds` in the first code cell. The optional Colab sweep reuses the T4 seed 0 log. We ran all nine configurations from scratch on the Mac.

For the [local baseline](configs/baseline.json), activate the environment above.

```bash
for seed in 0 1 2; do
    python run.py --experiment convmixer-baseline-mps \
        --run-name "mps_convmixer_s${seed}" --device=mps --seed="${seed}" || break
done
```

Keep the lid open during the [nine local runs](configs/patch_depth_mps.json).

```bash
caffeinate -i python run_patch_depth.py
```

The script skips completed runs and restarts interrupted ones at epoch 1. Our T4 estimate for the grid was 1.5 hours. We only timed the full grid on the Mac.

New runs write TXT files to `logs/` and metrics to `mlflow.db`. The analysis reads the four subfolders of `logs/`. Keep one complete log per configuration in each subfolder when updating the published results.

</details>

## 4. Experiments

### Patch size and depth

Can a deeper network make up for larger patches? We trained nine models with the same seed (0), width (256 channels) and kernel size (5 × 5). Each cell shows test accuracy after 25 epochs.

<img src="results/patch_depth_heatmap.png" width="700" alt="Test accuracy by patch size in rows and network depth in columns. The best result was 92.15% with 2 by 2 patches and 8 blocks.">

At 8 blocks, moving from 2 × 2 to 4 × 4 patches cost **3.85 percentage points**. With 8 × 8 patches the loss reached **14.38 points**. This was more than we expected in both cases.

Adding blocks helped with small patches. With 8 × 8 patches, the model starts with a 4 × 4 feature map and accuracy stayed close to 78% at every depth. We ran each configuration once, so small differences are hard to interpret.

<details>
<summary>How much did 8 and 16 blocks improve on 4 blocks?</summary>

![Change in accuracy relative to four blocks for each patch size](results/accuracy_vs_depth.png)

</details>

### Comparing ConvMixers at the same compute budget

The dotted lines connect models that use the same number of multiply-accumulate operations (MACs) per image. In both pairs, the shallower model with smaller patches scored higher.

![Accuracy against MACs per image. Each line uses one patch size and each point gives the number of blocks.](results/accuracy_vs_mac.png)

| MACs per image | 4 blocks | 16 blocks | Difference |
|---:|---|---|---:|
| 19.20M | 4 × 4 patches, **87.50%** | 8 × 8 patches, 77.66% | 9.84 pp |
| 74.45M | 2 × 2 patches, **91.03%** | 4 × 4 patches, 88.17% | 2.86 pp |

[compute.py](compute.py) counts convolution and linear layer MACs with `fvcore` for one 32 × 32 image. The [full results](results/summary.csv) include parameter counts and timings for all nine models.

### Next experiments

| Experiment | Status | Who |
|---|---|---|
| ResNet-44 and ViT-128/5 baselines | Pending | Anna |
| Compare the three models at similar parameter counts | Pending | Anna and Andrey |
| Strong vs. weak augmentation (W1) | Pending | Anna |
| Match the total training compute (W2) | Pending | Andrey and Anna |
| Reproduce Table 4 with 200 epochs | If time permits | Andrey |

## 5. Team

| Member | Responsibilities |
|---|---|
| Цивлин А ([SSHwizard07](https://github.com/SSHwizard07)) | Environment, ConvMixer runs, compute analysis, patch size and depth |
| Широкая А ([annashirokaia](https://github.com/annashirokaia)) | Pre-registration, ResNet and ViT baselines, augmentation experiments |
