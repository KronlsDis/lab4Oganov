import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run(script, processes, arguments, launcher="mpiexec"):
    env = os.environ.copy()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[variable] = "1"
    env["PYTHONUTF8"] = "1"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    command = [launcher, "-n", str(processes), sys.executable, "-B", str(script), *map(str, arguments)]
    output = subprocess.check_output(command, env=env, encoding="utf-8")
    return json.loads(output.splitlines()[-1])


def save_results(rows, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for method in dict.fromkeys(row["method"] for row in rows):
        baseline = next(row["seconds"] for row in rows if row["method"] == method and row["processes"] == 1)
        for row in rows:
            if row["method"] == method:
                row["speedup"] = baseline / row["seconds"]
                row["efficiency"] = row["speedup"] / row["processes"]
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for field, ylabel in (("seconds", "Время, с"), ("speedup", "Ускорение"), ("efficiency", "Эффективность")):
        fig, ax = plt.subplots(figsize=(8, 4))
        for method in dict.fromkeys(row["method"] for row in rows):
            part = sorted((r for r in rows if r["method"] == method), key=lambda r: r["processes"])
            ax.plot([row["processes"] for row in part], [row[field] for row in part], "o-", label=method)
        ax.set_xticks(sorted({row["processes"] for row in rows}))
        ax.set_xlabel("Число процессов")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name}: {rows[0]['M']} × {rows[0]['N']}")
        ax.grid()
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"{name}_{field}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--processes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--datasets", nargs="+", choices=list("ABC"), default=list("ABC"))
    args = parser.parse_args()
    script = Path(__file__).with_name("experiment.py")
    for name in args.datasets:
        rows = []
        for p in args.processes:
            rows.extend(run(script, p, [args.data / name, "--repeats", args.repeats], args.launcher))
            print(name, p, flush=True)
        save_results(rows, args.output, name)
