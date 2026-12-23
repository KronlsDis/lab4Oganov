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
    command = [launcher, "-n", str(processes), sys.executable, "-B", str(script)]
    command.extend(str(arg) for arg in arguments)
    output = subprocess.check_output(command, env=env, encoding="utf-8")
    return json.loads(output.splitlines()[-1])


def save_results(rows, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    # Для двух вариантов Ax и прогонки берём отдельный последовательный расчёт.
    baseline = {}
    for row in rows:
        if row["processes"] == 1:
            baseline[row["method"]] = row["seconds"]
    for row in rows:
        method = row["method"]
        if method in ("send_recv", "scatterv", "parallel", "optimized"):
            method = "sequential"
        row["speedup"] = baseline[method] / row["seconds"]
        row["efficiency"] = row["speedup"] / row["processes"]

    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    rows.sort(key=lambda row: row["processes"])
    for field, ylabel in (("seconds", "Время, с"), ("speedup", "Ускорение"),
                          ("efficiency", "Эффективность")):
        fig, ax = plt.subplots(figsize=(8, 4))
        for method in baseline:
            processes, values = [], []
            for row in rows:
                if row["method"] == method:
                    processes.append(row["processes"])
                    values.append(row[field])
            ax.plot(processes, values, "o-", label=method)
        ax.set_xticks(sorted({row["processes"] for row in rows}))
        ax.set_xlabel("Число процессов")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name}: {rows[0]['M']} × {rows[0]['N']}")
        if field == "seconds" and max(row[field] for row in rows) > 100*min(row[field] for row in rows):
            ax.set_yscale("log")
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
    if args.repeats < 1 or min(args.processes) < 1:
        parser.error("Число процессов и повторов должно быть положительным")
    processes = sorted(set([1] + args.processes))
    directory = Path(__file__).parent

    #Запускаем сами программы прошлых работ
    scripts = ["parallel_send_recv.py", "parallel_scatterv.py",
               "parallel_dot_product.py", "parallel_matvec.py",
               "parallel_cg_full.py", "parallel_cg_simple.py"]

    for name in args.datasets:
        rows = []
        arguments = [args.data / name, "--repeats", args.repeats]
        rows.extend(run(directory / "sequential.py", 1, arguments, args.launcher))
        for script in scripts:
            for p in processes:
                rows.extend(run(directory / script, p, arguments, args.launcher))
                print(name, script, p, flush=True)
        save_results(rows, args.output, name)
