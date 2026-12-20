"""Run the full local ConvMixer sweep, skipping completed configurations."""

import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "convmixer-patch-depth-mps"


def completed(client, name, params):
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return False
    runs = client.search_runs(
        [experiment.experiment_id],
        f"attributes.status = 'FINISHED' AND tags.mlflow.runName = '{name}'",
    )
    for run in runs:
        if any(run.data.params.get(k) != str(v) for k, v in params.items()):
            continue
        log = ROOT / "logs" / f"{name}_{run.info.run_id[:8]}.txt"
        if not log.is_file():
            log = ROOT / "logs" / "patch_depth" / log.name
        scores = client.get_metric_history(run.info.run_id, "test_acc")
        if log.is_file() and sorted(m.step for m in scores) == list(range(params["epochs"])):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print all commands without training")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/patch_depth_mps.json").read_text())
    grid = list(product(config["patch_sizes"], config["depths"]))
    if not args.dry_run:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=f"sqlite:///{ROOT / 'mlflow.db'}")

    for i, (patch, depth) in enumerate(grid, 1):
        params = dict(config["training"], psize=patch, depth=depth)
        name = f"mps_patch{patch}_depth{depth}_s{params['seed']}"
        cmd = [sys.executable, "run.py", "--experiment", EXPERIMENT, "--run-name", name]
        cmd.extend(f"--{key}={value}" for key, value in params.items())
        if args.dry_run:
            print(*cmd)
            continue
        print(f"[{i}/{len(grid)}] {name}", flush=True)
        if completed(client, name, params):
            print("Already completed, skipping.", flush=True)
            continue
        subprocess.run(cmd, cwd=ROOT, check=True)
        if not completed(client, name, params):
            raise RuntimeError(f"Incomplete metrics or missing log for {name}")


if __name__ == "__main__":
    main()
