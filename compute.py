"""Rebuild the reported per-run table from the curated logs, without training."""

import csv
import json
import re
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean

NEW_RUN = re.compile(
    r"(?P<model>convmixer|resnet44|vit)(?:_lr(?P<lr>[\d.]+)_holdout)?(?:_(?P<aug>weak))?"
    r"(?:_(?P<accum>accum))?(?:_e(?P<epochs>\d+))?_s(?P<seed>\d+)_(?P<run>[0-9a-f]{8})$"
)
NEW_GROUPS = ("lr_search", "baselines", "aug_weak", "equal_compute", "accum_check")
WEAK_M3 = "aug_weak_m3"
NAMES = {"convmixer": "ConvMixer", "resnet44": "ResNet-44", "vit": "ViT"}

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASE = json.loads((ROOT / "configs/baseline.json").read_text())
GRID = json.loads((ROOT / "configs/patch_depth_mps.json").read_text())
EPOCH = re.compile(
    r"Epoch: (\d+) \| Train Acc: ([\d.]+), Test Acc: ([\d.]+), "
    r"Time: ([\d.]+), lr: ([\d.]+)"
)


def weak_m3_params(seed):
    return {
        **BASE[WEAK_M3], "seed": seed, "epochs": BASE["epochs"], "batch-size": BASE["batch_size"],
        "psize": BASE["patch_size"], "depth": BASE["depth"], "hdim": BASE["width"],
        "conv-ks": BASE["kernel_size"],
    }


def check_weak_m3_log(path, seed):
    """Verify the effective train.py options, including the recipe injected by run.py."""
    if seed not in BASE["seeds"]:
        raise ValueError(f"Unexpected seed in {path}")
    line = next((s for s in path.read_text().splitlines() if s.startswith("Training config: ")), None)
    if line is None:
        raise ValueError(f"Missing training config in {path}")
    config = json.loads(line.removeprefix("Training config: "))
    expected = {**BASE["recipe"], **weak_m3_params(seed), "holdout": 0, "clip_norm": False}
    for key, value in expected.items():
        if config.get(key.replace("-", "_")) != value:
            raise ValueError(f"Expected {key}={value} in {path}")
    return config


def weak_group(rows, model):
    """Use one full ConvMixer cohort for both the figure and the W1 table."""
    if model == "ConvMixer":
        seeds = [int(r["seed"]) for r in rows if r["experiment"] == WEAK_M3]
        if seeds:
            if sorted(seeds) != sorted(BASE["seeds"]):
                raise ValueError(f"Expected seeds {BASE['seeds']} for {WEAK_M3}, found {seeds}")
            return WEAK_M3
    return "aug_weak"


def read_epochs(path, epochs=BASE["epochs"]):
    rows = EPOCH.findall(path.read_text())
    if [int(r[0]) for r in rows] != list(range(epochs)):
        raise ValueError(f"Missing, duplicate or out-of-order epochs in {path}")
    values = [tuple(map(float, r[1:])) for r in rows]
    if any(not (0 <= tr <= 1 and 0 <= te <= 1 and sec > 0) for tr, te, sec, _ in values):
        raise ValueError(f"Invalid metrics in {path}")
    return values


def reported_runs():
    # Keep reruns in logs/ separate from the archived inputs in each subfolder.
    p, d = BASE["patch_size"], BASE["depth"]
    yield "original", "r0-baseline.txt", "cuda", None, p, d
    for device, prefix in (("cuda", ""), ("mps", "mps_")):
        for seed in BASE["seeds"]:
            yield f"baseline_{device}", f"{prefix}convmixer_s{seed}_*.txt", device, seed, p, d
    seed = GRID["training"]["seed"]
    for p, d in product(GRID["patch_sizes"], GRID["depths"]):
        yield "patch_depth", f"mps_patch{p}_depth{d}_s{seed}_*.txt", "mps", seed, p, d


@lru_cache
def profile(patch, depth):
    import torch
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn.jit_handles import conv_flop_count, get_shape
    from train import ConvMixer

    # "same" padding traces as _convolution_mode, which fvcore otherwise skips.
    def same_conv(inputs, outputs):
        x, w = inputs[:2]
        return Counter(conv=conv_flop_count(get_shape(x), get_shape(w), get_shape(outputs[0])))

    width, kernel = BASE["width"], BASE["kernel_size"]
    model = ConvMixer(width, depth, kernel_size=kernel, patch_size=patch).eval()
    with torch.no_grad():
        analysis = FlopCountAnalysis(model, torch.zeros(1, 3, 32, 32))
        analysis.set_op_handle("aten::_convolution_mode", same_conv)
        analysis.set_op_handle("aten::gelu", None, "aten::add", None)
        counts = analysis.by_operator()
    macs = int(counts["conv"] + counts["linear"])
    # Independent check: patch embedding, depthwise + pointwise blocks, classifier.
    sites = (32 // patch) ** 2
    expected = sites * width * (3 * patch**2 + depth * (kernel**2 + width)) + width * 10
    if macs != expected:
        raise ValueError(f"MAC mismatch for p={patch}, d={depth}: {macs} vs {expected}")
    return sum(param.numel() for param in model.parameters()), macs


@lru_cache
def model_macs(name):
    import argparse
    import torch
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn.jit_handles import get_shape
    from train import build_model

    if name == "convmixer":
        return profile(BASE["patch_size"], BASE["depth"])[1]
    args = argparse.Namespace(model=name, vit_dim=128, vit_depth=5, vit_heads=4, vit_mlp=256, vit_psize=4)
    # In eval mode attention runs as one fused op that fvcore skips.
    model = build_model(args).train()

    def sdpa(inputs, outputs):
        b, h, n, d = get_shape(inputs[0])
        return Counter(attention=2 * b * h * n * n * d)

    with torch.no_grad():
        analysis = FlopCountAnalysis(model, torch.zeros(1, 3, 32, 32))
        analysis.set_op_handle("aten::scaled_dot_product_attention", sdpa)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        counts = analysis.by_operator()
    macs = int(counts["conv"] + counts["linear"] + counts.get("attention", 0))
    if name == "vit":
        # Independent check: patch embedding, projections, MLP, attention, classifier.
        d, n, mlp, p = 128, 65, 256, 4
        expected = 64 * 3 * p * p * d + 5 * (4 * d * d * n + 2 * d * mlp * n + 2 * n * n * d) + d * 10
        if macs != expected:
            raise ValueError(f"MAC mismatch for ViT: {macs} vs {expected}")
    return macs


def best_lr(model):
    scores = {}
    for path in (ROOT / "logs/lr_search").glob(f"{model}_lr*_holdout_s0_*.txt"):
        rows = EPOCH.findall(path.read_text())
        if len(rows) == BASE["epochs"]:
            scores[NEW_RUN.match(path.stem)["lr"]] = float(rows[-1][2])
    return max(scores, key=scores.get) if scores else None


def new_runs(partial=False):
    lrs = json.loads((ROOT / "configs/baselines_mps.json").read_text())
    seen = {}
    for group in (*NEW_GROUPS, WEAK_M3):
        for path in sorted((ROOT / "logs" / group).glob("*.txt")):
            match = NEW_RUN.match(path.stem)
            if match is None:
                raise ValueError(f"Unexpected log name {path}")
            m = match.groupdict()
            text = path.read_text()
            epochs = int(m["epochs"] or BASE["epochs"])
            try:
                values = read_epochs(path, epochs)
            except ValueError:
                if partial:
                    continue
                raise
            seed = int(m["seed"])
            key = (group, m["model"], seed, float(m["lr"]) if m["lr"] else None)
            if key in seen:
                raise ValueError(f"Duplicate runs: {seen[key]} and {path}")
            seen[key] = path
            if group == WEAK_M3:
                if path.stem != f"convmixer_weak_s{seed}_{m['run']}":
                    raise ValueError(f"Unexpected M3 run name: {path}")
                config = check_weak_m3_log(path, seed)
                lr, accum = config["lr_max"], config["accum"]
            else:
                lr = m["lr"] or (lrs["convmixer_lr"] if m["model"] == "convmixer" else best_lr(m["model"]))
                accum = lrs["accum"].get(m["model"], 1) if group in ("aug_weak", "accum_check") else 1
            times = [r[2] for r in values]
            yield dict(
                experiment=group, model=NAMES[m["model"]], device="mps", precision="FP32",
                seed=seed, patch_size=BASE["patch_size"] if m["model"] == "convmixer" else "",
                depth=BASE["depth"] if m["model"] == "convmixer" else "",
                parameters=int(re.search(r"Parameters: (\d+)", text)[1]), macs=model_macs(m["model"]),
                train_acc_pct=f"{100 * values[-1][0]:.2f}", test_acc_pct=f"{100 * values[-1][1]:.2f}",
                mean_epoch_s=round(mean(times), 2), total_epoch_s=round(sum(times), 1),
                run_id_prefix=m["run"], log=path.relative_to(ROOT).as_posix(),
                lr=float(lr), aug=m["aug"] or "strong", epochs=epochs,
                accum=accum,
                eval_split="holdout" if m["lr"] else "test",
            )


def summarize(partial=False):
    for row in convmixer_runs():
        yield dict(row, lr=BASE["recipe"]["lr-max"], aug="strong", epochs=BASE["epochs"],
                   accum=1, eval_split="test")
    rows = list(new_runs(partial))
    if not partial:
        weak_group(rows, "ConvMixer")
    yield from rows


def convmixer_runs():
    for group, pattern, device, seed, patch, depth in reported_runs():
        folder = ROOT / "logs" / group
        matches = list(folder.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one log for {folder / pattern}, found {len(matches)}")
        path = matches[0]
        epochs = read_epochs(path)
        times = [r[2] for r in epochs]
        params, macs = profile(patch, depth)
        yield dict(
            experiment=group, model="ConvMixer", device=device,
            precision="AMP" if device == "cuda" else "FP32", seed=seed,
            patch_size=patch, depth=depth, parameters=params, macs=macs,
            train_acc_pct=f"{100 * epochs[-1][0]:.2f}", test_acc_pct=f"{100 * epochs[-1][1]:.2f}",
            mean_epoch_s=round(mean(times), 2), total_epoch_s=round(sum(times), 1),
            run_id_prefix=path.stem.rsplit("_", 1)[1] if seed is not None else "",
            log=path.relative_to(ROOT).as_posix(),
        )


if __name__ == "__main__":
    import sys
    rows = list(summarize(partial="--partial" in sys.argv))
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to results/summary.csv")
