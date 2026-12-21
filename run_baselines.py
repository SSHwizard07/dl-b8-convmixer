"""Run the lr search, baselines, weak augmentation and equal compute, skipping finished runs."""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from compute import BASE, NEW_GROUPS, WEAK_M3, check_weak_m3_log, read_epochs, weak_m3_params

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/baselines_mps.json").read_text())
EPOCH = re.compile(r"Epoch: (\d+) \| Train Acc: [\d.]+, Test Acc: ([\d.]+)")


def finished(folder, name, epochs):
    complete = []
    for log in sorted(folder.glob(f"{name}_*.txt")):
        steps = [int(e) for e, _ in EPOCH.findall(log.read_text())]
        if steps == list(range(epochs)):
            read_epochs(log, epochs)
            if folder.name == WEAK_M3:
                check_weak_m3_log(log, int(name.rsplit("_s", 1)[1]))
            complete.append(log)
        elif len(steps) >= epochs:
            raise ValueError(f"Unexpected epoch sequence in {log}")
    if len(complete) > 1:
        raise ValueError(f"Duplicate completed runs for {name} in {folder}")
    return complete[0] if complete else None


def final_acc(log):
    return float(EPOCH.findall(log.read_text())[-1][1])


def best_lr(model):
    search = CONFIG["lr_search"]
    scores = {}
    for lr in search["lr"][model]:
        log = finished(ROOT / "logs/lr_search", f"{model}_lr{lr}_holdout_s{search['seed']}",
                       CONFIG["training"]["epochs"])
        if log is None:
            raise RuntimeError(f"lr search for {model} is not finished")
        scores[lr] = final_acc(log)
    return max(scores, key=scores.get), scores


def equal_compute_epochs(model):
    from compute import model_macs
    base = model_macs("convmixer") * CONFIG["training"]["epochs"]
    return round(base / model_macs(model))


def plan(stage):
    seeds, search = CONFIG["seeds"], CONFIG["lr_search"]
    if stage == WEAK_M3:
        for seed in BASE["seeds"]:
            yield f"convmixer_weak_s{seed}", weak_m3_params(seed)
    elif stage == "lr_search":
        for model, lrs in search["lr"].items():
            for lr in lrs:
                yield (f"{model}_lr{lr}_holdout_s{search['seed']}",
                       dict(model=model, seed=search["seed"], holdout=search["holdout"], **{"lr-max": lr}))
    elif stage == "baselines":
        for model in search["lr"]:
            for seed in seeds:
                yield f"{model}_s{seed}", dict(model=model, seed=seed, **{"lr-max": best_lr(model)[0]})
    elif stage == "aug_weak":
        for model in ("convmixer", *search["lr"]):
            lr = CONFIG["convmixer_lr"] if model == "convmixer" else best_lr(model)[0]
            for seed in seeds:
                yield f"{model}_weak_s{seed}", dict(model=model, seed=seed, aug="weak", **{"lr-max": lr})
    elif stage == "accum_check":
        seed = seeds[0]
        yield f"convmixer_accum_s{seed}", dict(model="convmixer", seed=seed, **{"lr-max": CONFIG["convmixer_lr"]})
    elif stage == "equal_compute":
        for model in CONFIG["equal_compute_models"]:
            epochs = equal_compute_epochs(model)
            for seed in seeds:
                yield (f"{model}_e{epochs}_s{seed}",
                       dict(model=model, seed=seed, epochs=epochs, **{"lr-max": best_lr(model)[0]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*NEW_GROUPS, WEAK_M3), nargs="+", default=NEW_GROUPS,
                        help="The M3 Max weak series requires explicit --stage aug_weak_m3")
    parser.add_argument("--models", nargs="+", default=["convmixer", "resnet44", "vit"])
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without training")
    args = parser.parse_args()

    if WEAK_M3 in args.stage and not args.dry_run:
        # A second launcher must not move an active run's log to incomplete/.
        import fcntl
        lock_dir = ROOT / "logs/incomplete"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with (lock_dir / "aug_weak_m3.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("The M3 Max weak series is already running")
            run_stages(args)
    else:
        run_stages(args)


def run_stages(args):
    for stage in args.stage:
        folder = ROOT / "logs" / stage
        if stage not in ("lr_search", WEAK_M3) and not args.dry_run:
            for model in CONFIG["lr_search"]["lr"]:
                lr, scores = best_lr(model)
                print(f"{model}: holdout accuracy by lr {scores}, using {lr}", flush=True)
        for name, params in plan(stage):
            if params["model"] not in args.models:
                continue
            if stage != WEAK_M3:
                params = dict(CONFIG["training"], **params)
                if params["model"] in CONFIG["accum"]:
                    params["accum"] = CONFIG["accum"][params["model"]]
            cmd = [sys.executable, "run.py", "--experiment", f"baselines-{stage}",
                   "--run-name", name, "--log-dir", f"logs/{stage}"]
            cmd += [f"--{key}={value}" for key, value in params.items()]
            if args.dry_run:
                print(*cmd)
                continue
            if finished(folder, name, params["epochs"]):
                print(f"[{stage}] {name}: already finished, skipping", flush=True)
                continue
            for partial in folder.glob(f"{name}_*.txt"):
                archive = ROOT / "logs/incomplete" / stage
                archive.mkdir(parents=True, exist_ok=True)
                shutil.move(partial, archive)
            print(f"[{stage}] {name}: starting", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            log = finished(folder, name, params["epochs"])
            if log is None:
                raise RuntimeError(f"Incomplete log for {name}")
            print(f"[{stage}] {name}: done, final accuracy {final_acc(log):.4f}", flush=True)


if __name__ == "__main__":
    main()
