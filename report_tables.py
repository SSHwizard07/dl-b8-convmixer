"""Write the LaTeX tables of the report from results/summary.csv and the throughput benchmark."""

import csv
from pathlib import Path
from statistics import mean, stdev

from compute import WEAK_M3, weak_group

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report" / "tables"
MISSING = r"\pending{считается}"
MODELS = ("ConvMixer", "ResNet-44", "ViT")
PAPER_PATCH = {2: 95.00, 4: 92.61, 8: 85.57}
SIZE = {"ConvMixer": ("0{,}59M", "148{,}1M"), "ResNet-44": ("0{,}66M", "97{,}2M"), "ViT": ("0{,}68M", "48{,}4M")}


def num(x, digits=2):
    return f"{x:.{digits}f}".replace(".", "{,}")


def runs(rows, **where):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in where.items())]


def acc(rs):
    return [float(r["test_acc_pct"]) for r in rs]


def stat(rs, n=3):
    a = acc(rs)
    if len(a) < n:
        return MISSING
    return f"${num(mean(a))} \\pm {num(stdev(a))}$"


def seeds(rs):
    a = [num(x) for x in acc(sorted(rs, key=lambda r: int(r["seed"])))]
    return ", ".join(a) if a else MISSING


def strong(rows, model):
    if model == "ConvMixer":
        return runs(rows, experiment="baseline_mps")
    return runs(rows, experiment="baselines", model=model)


def table(name, spec, header, body):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule"]
    lines += [" & ".join(map(str, row)) + r" \\" for row in body]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main():
    with (ROOT / "results/summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    weak_groups = {model: weak_group(rows, model) for model in MODELS}
    bench_path = ROOT / "results/throughput_mps.csv"
    bench = {}
    if bench_path.exists():
        with bench_path.open() as f:
            names = {"convmixer": "ConvMixer", "resnet44": "ResNet-44", "vit": "ViT"}
            bench = {names[r["model"]]: r for r in csv.DictReader(f)}

    cuda = runs(rows, experiment="baseline_cuda")
    mps = runs(rows, experiment="baseline_mps")
    original = runs(rows, experiment="original")[0]
    table("convmixer", "lcc", r"Запуск & Точность, \% & По сидам 0, 1, 2", [
        ["Статья, README авторов, 25 эпох", "92{,}60", "—"],
        ["R0, запуск как есть, T4", num(float(original["test_acc_pct"])), "сид не задан"],
        ["T4, AMP", stat(cuda), seeds(cuda)],
        ["M3 Max, FP32", stat(mps), seeds(mps)],
        ["Статья, Table 4, 200 эпох", "95{,}21", "не воспроизводили"],
    ])

    body = []
    for model in MODELS:
        rs = strong(rows, model)
        any_row = rs[0] if rs else None
        params, macs = SIZE[model]
        lr = num(float(any_row["lr"]), 3).rstrip("0").rstrip(",{}") if any_row else MISSING
        speed = num(float(bench[model]["train_images_per_s"]), 0) if model in bench else MISSING
        body.append([model, params, macs, lr, stat(rs), seeds(rs), speed])
    table("core", "lcccccc",
          r"Модель & Параметры & MAC & lr & Точность, \% & По сидам & Картинок/с, M2", body)

    body = []
    for model in ("ResNet-44", "ViT"):
        for r in sorted(runs(rows, experiment="lr_search", model=model), key=lambda r: float(r["lr"])):
            body.append([model, num(float(r["lr"]), 3), num(float(r["test_acc_pct"]))])
    table("lr_search", "lcc", r"Модель & lr & Точность на 5000 отложенных, \%", body or [[MISSING, "", ""]])

    body = []
    for model in MODELS:
        s, w = strong(rows, model), runs(rows, experiment=weak_groups[model], model=model)
        diff = num(mean(acc(w)) - mean(acc(s))) if len(s) == 3 and len(w) == 3 else MISSING
        body.append([model, stat(s), stat(w), diff])
    table("w1", "lccc", r"Модель & Strong, \% & Weak, \% & Weak − strong, п.п.", body)

    body = []
    cm = strong(rows, "ConvMixer")
    body.append(["ConvMixer", 25, num(25 * 148.11, 0), stat(cm)])
    for model in ("ResNet-44", "ViT"):
        rs = runs(rows, experiment="equal_compute", model=model)
        epochs = rs[0]["epochs"] if rs else MISSING
        total = num(int(rs[0]["epochs"]) * int(rs[0]["macs"]) / 1e6, 0) if rs else MISSING
        body.append([model, epochs, total, stat(rs)])
    table("w2", "lccc", r"Модель & Эпох & MAC за обучение на картинку, M & Точность, \%", body)

    control = runs(rows, experiment="accum_check")
    m3 = [r for r in mps if r["seed"] == "0"]
    body = [
        ["M3 Max", "512", num(float(m3[0]["test_acc_pct"])) if m3 else MISSING],
        ["M2", r"4 × 128", num(float(control[0]["test_acc_pct"])) if control else MISSING],
    ]
    if weak_groups["ConvMixer"] == WEAK_M3:
        for row, group in zip(body, (WEAK_M3, "aug_weak")):
            row.append(stat(runs(rows, experiment=group, model="ConvMixer")))
        table("accum", "lccc", r"Устройство & Батч & Strong (сид 0), \% & Weak (3 сида), \%", body)
    else:
        table("accum", "lcc", r"Сид 0, strong & Батч & Точность, \%", body)

    grid = {int(r["patch_size"]): float(r["test_acc_pct"])
            for r in runs(rows, experiment="patch_depth", depth="8")}
    body = []
    for p, paper in PAPER_PATCH.items():
        body.append([p, num(paper), num(paper - PAPER_PATCH[2]), num(grid[p]), num(grid[p] - grid[2])])
    table("patch", "ccccc",
          r"Патч & Статья, \% & Δ, п.п. & Мы, \% & Δ, п.п.", body)

    order = ("original", "baseline_cuda", "baseline_mps", "patch_depth", "lr_search",
             "baselines", "aug_weak", "equal_compute", "accum_check", WEAK_M3)
    body = []
    for r in sorted(rows, key=lambda r: (order.index(r["experiment"]), r["model"], r["seed"])):
        body.append([r["experiment"].replace("_", r"\_"), r["model"], r["device"].upper(), r["seed"] or "—",
                     f"{r['patch_size']}/{r['depth']}" if r["patch_size"] else "—", r["aug"], r["epochs"],
                     num(float(r["lr"]), 3), num(float(r["test_acc_pct"])), num(float(r["mean_epoch_s"]), 1)])
    head = r"Эксперимент & Модель & Устр. & Сид & p/d & Аугм. & Эпох & lr & Точность, \% & с/эпоху \\"
    lines = [r"\begin{longtable}{llllllllll}", r"\toprule", head, r"\midrule", r"\endhead"]
    lines += [" & ".join(map(str, row)) + r" \\" for row in body] + [r"\bottomrule", r"\end{longtable}"]
    (OUT / "all_runs.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote tables to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
