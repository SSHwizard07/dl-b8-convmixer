# B8: ConvMixer Reproduction

We reproduced the authors’ 25-epoch ConvMixer baseline on CIFAR-10 and compared it with ResNet-44 and ViT. ConvMixer led ResNet-44 by **1.60 percentage points** after 25 epochs. When we matched the approximate compute budget, the gap narrowed to **0.30 points**.

DL, HSE, 2026

## 1. Project Links

- **Paper:** [Patches Are All You Need?](https://arxiv.org/abs/2201.09792)
- **Code:** [Original ConvMixer](https://github.com/locuslab/convmixer) | [CIFAR-10 implementation](https://github.com/locuslab/convmixer-cifar10)
- **Project:** [Final report (PDF, Russian)](report.pdf) | [Pre-registration](preregistration.pdf) | [Decision journal](DECISIONS.md)
- **Results:** [Training logs](logs/) | [All 49 runs (CSV)](results/summary.csv) | [Throughput](results/throughput_mps.csv) | [LaTeX tables](report/tables/)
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

| Hardware | Software | Precision | Experiments |
|---|---|---|---|
| Colab T4, 15 GB | PyTorch 2.11.0+cu130 (R0) | CUDA, AMP | R0 and seeded ConvMixer runs |
| Apple M3 Max, 36 GB | Python 3.11.9, PyTorch 2.15.0, torchvision 0.29.2 | MPS, FP32 | ConvMixer strong and weak runs, patch size × depth |
| Apple M2, 8 GB | Python 3.12, PyTorch 2.9.1, torchvision 0.24.1 | MPS, FP32 | LR search, ResNet and ViT, ConvMixer accumulation controls and throughput |

The original T4 budget estimates were 3.5 hours for LR search and baselines, 2.5 hours for W1 and 2.5 hours for W2. We ran those comparisons on Apple Silicon.

A seeded ConvMixer run took about 28 minutes on the T4 and 21 to 29 minutes on the M3 Max. After reaching the Colab GPU limit, we completed the nine patch and depth runs on the M3 Max in about two hours.

<details>
<summary><b>Rebuild the CSV, plots and LaTeX tables</b></summary>

The [pinned versions](requirements.txt) match the M3 Max environment. From the repository root, run these commands on CPU using the included logs and [benchmark CSV](results/throughput_mps.csv). No training or dataset download is needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python compute.py
python plot.py
python report_tables.py
```

To rebuild the [report](report/report.tex) after these steps, run the following command from the repository root. We used Tectonic 0.17.0 with Georgia and Arial on macOS. The source falls back to DejaVu Serif and Sans. Different fonts may change page breaks.

```bash
tectonic report/report.tex
```

Tables 1–4 and the appendix result tables use the generated LaTeX files. Table 5 lists the individual W2 scores from `baseline_mps` and `equal_compute` in the CSV. Table 6 uses the generated patch comparison. Table 7 compares the measured results with the [pre-registration](preregistration.pdf).

Each row in [summary.csv](results/summary.csv) links to a log. The 49 runs cover 1,420 epochs. For the eight learning rate trials, `eval_split=holdout` identifies validation scores in the `test_acc_pct` column. Epoch times include evaluation and exclude process startup. We kept both slow epochs in the [MPS seed 2 run](logs/baseline_mps/mps_convmixer_s2_1b5f4fa7.txt).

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

These commands write new ConvMixer logs to `logs/`. The analysis reads the archived runs from the experiment subfolders.

</details>

<details>
<summary><b>Inspect the MPS comparison runs and MLflow metrics</b></summary>

[run_baselines.py](run_baselines.py) uses [baselines_mps.json](configs/baselines_mps.json). Preview the 30 commands with the archived learning rate search results in place.

```bash
python run_baselines.py --dry-run
```

Without `--dry-run`, the script skips runs with complete logs in the corresponding stage folder. The repository already includes all 30 logs. The default stages are `lr_search`, `baselines`, `aug_weak`, `equal_compute` and `accum_check`.

The three [ConvMixer weak runs on M3 Max](logs/aug_weak_m3/) use a separate stage with the [baseline settings](configs/baseline.json). They took 74.5 minutes in total.

```bash
caffeinate -i python run_baselines.py --stage aug_weak_m3
```

To repeat this stage from scratch, use a separate working copy with an empty `logs/aug_weak_m3/` folder. Completed seeds are skipped. A rerun starts any interrupted seed from the first epoch.

Training through [run.py](run.py) records metrics in a local SQLite database. To inspect your own runs, start MLflow from the repository root.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

</details>

## 4. Experiments

### 4.1. Architecture comparison

We trained all three models for 25 epochs with AdamW, strong augmentation and a batch size of 512. We report final test accuracy as the mean ± sample standard deviation over seeds 0, 1 and 2. ConvMixer ran on the M3 Max and the other models ran on the M2.

| Model | Parameters | MACs per image | Peak LR | Test accuracy |
|---|---:|---:|---:|---:|
| [ConvMixer-256/8](logs/baseline_mps/) | 594K | 148.11M | 0.05 | **92.29 ± 0.12%** |
| [ResNet-44](logs/baselines/) | 659K | 97.17M | 0.05 | 90.69 ± 0.09% |
| [ViT-128/5](logs/baselines/) | 679K | 48.40M | 0.005 | 78.93 ± 0.30% |

ConvMixer had the fewest parameters but used 1.52 times as many MACs per image as ResNet-44 and 3.06 times as many as ViT.

<details>
<summary>How did we choose the learning rates?</summary>

We kept the authors’ peak learning rate for ConvMixer. For each [ResNet and ViT trial](logs/lr_search/), we used seed 0, trained on the same 45,000 training images and evaluated on the remaining 5,000 after 25 epochs. We then trained each model on all 50,000 images with its best validation setting.

| ResNet-44 peak LR | Validation accuracy | ViT peak LR | Validation accuracy |
|---:|---:|---:|---:|
| 0.01 | 90.78% | 0.001 | 74.04% |
| 0.02 | 91.02% | 0.002 | 76.54% |
| **0.05** | **91.30%** | **0.005** | **77.16%** |
| 0.10 | 90.88% | 0.010 | 76.74% |

</details>

### 4.2. Strong vs. weak augmentation (W1)

The strong recipe uses horizontal flips and RandAugment (two operations, magnitude 12). The weak recipe uses random crops with four pixels of padding and horizontal flips. We kept both recipes on the same machine for each model, with batches of 512 and no gradient accumulation. [ConvMixer](logs/aug_weak_m3/) ran on the M3 Max and [ResNet-44 and ViT](logs/aug_weak/) ran on the M2.

| Model | Strong | Weak | Weak − strong |
|---|---:|---:|---:|
| ConvMixer | 92.29 ± 0.12% | 91.11 ± 0.08% | −1.19 pp |
| ResNet-44 | 90.69 ± 0.09% | 90.68 ± 0.16% | −0.01 pp |
| ViT | 78.93 ± 0.30% | 79.11 ± 0.37% | +0.18 pp |

![Final test accuracy for each seed and the mean under both augmentation recipes](results/model_comparison.png)

ConvMixer scored higher with strong augmentation on all three seeds. Its lead over ResNet-44 narrowed from 1.60 to **0.43 percentage points** with weak augmentation. We computed differences before rounding the means. Both cropping and RandAugment changed, so the comparison measures their combined effect.

<details>
<summary>ConvMixer results by seed and the M2 control</summary>

| Seed | Strong, M3 Max | Weak, M3 Max | Weak − strong |
|---:|---:|---:|---:|
| 0 | 92.15% | 91.03% | −1.12 pp |
| 1 | 92.37% | 91.11% | −1.26 pp |
| 2 | 92.36% | 91.18% | −1.18 pp |

We kept the [original weak runs on M2](logs/aug_weak/) as a separate control. They averaged 91.04 ± 0.26%. To fit the model in memory, we accumulated gradients over four groups of 128 images. BatchNorm computed statistics for each group separately. On the M2, seed 0 reached 92.52% with [strong augmentation](logs/accum_check/) and 90.84% with weak augmentation.

</details>

### 4.3. Matching the compute budget (W2)

We multiplied forward-pass MACs per image by the number of epochs and rounded the [baseline training schedules](logs/equal_compute/) to the nearest whole epoch. Both budgets were within 1% of ConvMixer’s. This measure excludes the backward pass and optimizer updates.

| Model | Epochs | MACs per image × epochs | Test accuracy |
|---|---:|---:|---:|
| ConvMixer | 25 | 3.703G | **92.29 ± 0.12%** |
| ResNet-44 | 38 | 3.693G | 91.99 ± 0.38% |
| ViT | 77 | 3.727G | 85.76 ± 0.21% |

ResNet-44 gained 1.30 percentage points over its 25-epoch result and finished within 0.30 points of ConvMixer on average. ResNet-44 scored higher on seed 0. ViT gained 6.83 points over its 25-epoch result.

### 4.4. Training throughput

We benchmarked all three models on the same M2 in FP32 with synthetic batches of 128. Each step included the forward pass, backpropagation and an AdamW update. After five warm-up steps, we recorded the fastest of three 30-step trials.

| Model | Images/s | Estimated seconds per 50,000 images |
|---|---:|---:|
| ConvMixer | 375.6 | 133.1 |
| ResNet-44 | **1,385.8** | 36.1 |
| ViT | 1,164.8 | 42.9 |

The time estimates exclude data loading, augmentation and evaluation. Running the benchmark replaces [throughput_mps.csv](results/throughput_mps.csv) with measurements from the current machine.

```bash
python bench.py --device mps --batch-size 128 --steps 30 --repeats 3
```

### 4.5. Patch size and depth

Can a deeper network make up for larger patches? We trained nine models with the same seed (0), width (256 channels) and kernel size (5 × 5). Each cell shows test accuracy after 25 epochs.

<img src="results/patch_depth_heatmap.png" width="700" alt="Test accuracy by patch size in rows and network depth in columns. The best result was 92.15% with 2 by 2 patches and 8 blocks.">

At 8 blocks, moving from 2 × 2 to 4 × 4 patches cost **3.85 percentage points**. With 8 × 8 patches the loss reached **14.38 points**. This was more than we expected in both cases.

Adding blocks helped with small patches. With 8 × 8 patches, the model starts with a 4 × 4 feature map and accuracy stayed close to 78% at every depth. We ran each configuration once, so small differences are hard to interpret.

<details>
<summary>How much did 8 and 16 blocks improve on 4 blocks?</summary>

![Change in accuracy relative to four blocks for each patch size](results/accuracy_vs_depth.png)

</details>

### 4.6. Comparing ConvMixers at the same compute budget

The dotted lines connect models that use the same number of multiply-accumulate operations (MACs) per image. In both pairs, the shallower model with smaller patches scored higher.

![Accuracy against MACs per image. Each line uses one patch size and each point gives the number of blocks.](results/accuracy_vs_mac.png)

| MACs per image | 4 blocks | 16 blocks | Difference |
|---:|---|---|---:|
| 19.20M | 4 × 4 patches, **87.50%** | 8 × 8 patches, 77.66% | 9.84 pp |
| 74.45M | 2 × 2 patches, **91.03%** | 4 × 4 patches, 88.17% | 2.86 pp |

[compute.py](compute.py) counts convolution and linear layer MACs with `fvcore` for one 32 × 32 image. The [full results](results/summary.csv) include parameter counts and timings for all nine models.

## 5. Team

| Member | Responsibilities |
|---|---|
| Цивлин А ([SSHwizard07](https://github.com/SSHwizard07)) | Environment, MLflow, ConvMixer baselines and W1 on M3 Max, MAC analysis, patch size and depth |
| Широкая А ([annashirokaia](https://github.com/annashirokaia)) | Pre-registration, ResNet and ViT, LR search, W1 and W2, throughput, LaTeX tables |
