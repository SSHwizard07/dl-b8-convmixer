"""Measure training throughput on synthetic batches, without data loading."""

import argparse
import csv
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

from compute import RESULTS, model_macs
from train import build_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="mps")
parser.add_argument("--batch-size", default=512, type=int)
parser.add_argument("--steps", default=30, type=int)
parser.add_argument("--repeats", default=3, type=int)
parser.add_argument("--models", nargs="+", default=["convmixer", "resnet44", "vit"])
args = parser.parse_args()

device = torch.device(args.device)
sync = torch.mps.synchronize if device.type == "mps" else torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
rows = []
for name in args.models:
    cfg = SimpleNamespace(model=name, hdim=256, depth=8, psize=2, conv_ks=5,
                          vit_dim=128, vit_depth=5, vit_heads=4, vit_mlp=256, vit_psize=4)
    torch.manual_seed(0)
    model = build_model(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(args.batch_size, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (args.batch_size,), device=device)

    def step():
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()

    for _ in range(5):
        step()
    sync()
    speeds = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        for _ in range(args.steps):
            step()
        sync()
        speeds.append(args.steps * args.batch_size / (time.perf_counter() - start))
    best = max(speeds)
    rows.append(dict(model=name, device=args.device, batch_size=args.batch_size,
                     parameters=sum(p.numel() for p in model.parameters()),
                     macs=model_macs(name), train_images_per_s=round(best, 1),
                     train_epoch_s=round(50000 / best, 1)))
    print(rows[-1], flush=True)
    del model, opt

RESULTS.mkdir(exist_ok=True)
with (RESULTS / f"throughput_{args.device}.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
