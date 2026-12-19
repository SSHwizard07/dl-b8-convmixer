import re
from pathlib import Path
from statistics import mean, stdev
import matplotlib.pyplot as plt

log = Path("logs/r0-baseline.txt").read_text()

pattern = (
    r"Epoch: (\d+) \| Train Acc: ([\d.]+), "
    r"Test Acc: ([\d.]+), Time: ([\d.]+), lr: ([\d.]+)"
)

rows = [list(map(float, x)) for x in re.findall(pattern, log)]
if not rows:
    raise ValueError("No epoch metrics found in log")

epochs, train, test, times, lr = zip(*rows)
epochs = [int(x) + 1 for x in epochs]

Path("results").mkdir(exist_ok=True)

plt.plot(epochs, train, label="Train")
plt.plot(epochs, test, label="Test")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ConvMixer-256/8 on CIFAR-10")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("results/accuracy.png", dpi=150, bbox_inches="tight")
plt.close()

plt.plot(epochs, lr)
plt.xlabel("Epoch")
plt.ylabel("Learning rate")
plt.title("Learning Rate Schedule")
plt.grid(alpha=0.3)
plt.savefig("results/learning_rate.png", dpi=150, bbox_inches="tight")
plt.close()

# Use the reported MLflow runs even when the directory contains later repeats.
run_ids = ["4fb09904", "38c946a5", "f9146fcf"]
seed_logs = [Path(f"logs/convmixer_s{seed}_{run_id}.txt") for seed, run_id in enumerate(run_ids)]
if all(path.exists() for path in seed_logs):
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    final = []
    colors = ["#006D77", "#CC5400", "#5748B5"]
    for seed, path in enumerate(seed_logs):
        color = colors[seed]
        metrics = re.findall(pattern, path.read_text())
        if [int(row[0]) for row in metrics] != list(range(25)):
            raise ValueError(f"Expected 25 consecutive epochs in {path}")
        scores = [100 * float(row[2]) for row in metrics]
        final.append(scores[-1])
        full.plot(range(1, 26), scores, color=color, label=f"Seed {seed}")
        zoom.plot(range(21, 26), scores[-5:], "o-", color=color)

    full.set(title="All 25 epochs", ylabel="Test accuracy (%)", xticks=[1, 5, 10, 15, 20, 25])
    full.legend(frameon=False)
    zoom.set(title="Last five epochs", xticks=range(21, 26))
    for ax in (full, zoom):
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("results/seed_accuracy.png", dpi=150)
    plt.close(fig)
    print(f"Final test accuracy (mean ± sample SD): {mean(final):.2f} ± {stdev(final):.2f}%")

print("Plots saved to results/")
