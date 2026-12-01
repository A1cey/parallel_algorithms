#!/usr/bin/env python
"""Run the matrix multiplication benchmark and plot the results.

    python eval.py run result.txt          # measure (see --help for options)
    python eval.py plot result.txt         # create plot.pdf

The experiment is a weak-scaling experiment: every process holds a local block
of fixed side length (--local-sizes), so the global matrix grows with the
number of processes p. The work per process then grows with sqrt(p), which is
shown as a dashed reference line in the plot.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ALGORITHMS = ["gather", "simple", "cannon"]


def default_ranks():
    """Square numbers up to the number of (logical) cores of this machine."""
    cores = os.cpu_count() or 4
    return [q * q for q in range(1, math.isqrt(cores) + 1)]


def is_open_mpi(mpiexec):
    try:
        out = subprocess.run(
            [mpiexec, "--version"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(s in out.stdout + out.stderr for s in ["Open MPI", "OpenRTE", "prterun"])


def run_experiment(args):
    executable = Path(args.build_dir) / "MatMult"
    if not executable.exists():
        sys.exit(f"{executable} not found. Build the project first.")
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit("mpiexec not found. Is MPI installed?")
    open_mpi = is_open_mpi(mpiexec)
    cores = os.cpu_count() or 1

    problems = []
    with open(args.output_file, "w") as out:
        for p in args.ranks:
            q = math.isqrt(p)
            if q * q != p:
                print(f"skipping p={p}: not a square number")
                continue
            for local_size in args.local_sizes:
                for algorithm in args.algorithms:
                    n = q * local_size
                    print(f"p={p:3} n={n:5} (local {local_size}) {algorithm:7}", end=" ", flush=True)
                    cmd = [mpiexec, "-n", str(p)]
                    if open_mpi and p > cores:
                        cmd.append("--oversubscribe")
                    cmd += [
                        str(executable),
                        "--matrix-size", str(n),
                        "--algorithm", algorithm,
                        "--runs", str(args.runs),
                    ]
                    try:
                        res = subprocess.run(
                            cmd, capture_output=True, text=True, timeout=args.timeout
                        )
                    except subprocess.TimeoutExpired:
                        print(f"timeout (> {args.timeout} s)")
                        out.write(f"TIMEOUT num_ranks={p} size={n} name={algorithm}\n")
                        problems.append(f"p={p} n={n} {algorithm}: timeout")
                        continue
                    if res.returncode != 0:
                        print("failed")
                        problems.append(
                            f"p={p} n={n} {algorithm}: exit code {res.returncode}\n{res.stderr.strip()}"
                        )
                        continue
                    out.write(res.stdout)
                    out.flush()
                    times = [
                        int(line.split("duration_us=")[1]) / 1000
                        for line in res.stdout.splitlines()
                        if line.startswith("LOG ")
                    ]
                    if times:
                        print(f"median {sorted(times)[len(times) // 2]:9.2f} ms")
                    else:
                        print("no output")
    if problems:
        print("\nProblems:")
        for problem in problems:
            print(f"  {problem}")
    if any(p > cores for p in args.ranks):
        print(
            f"\nNote: this machine has {cores} (logical) cores. Measurements with "
            "more processes than cores are not meaningful."
        )


def parse_results(result_file):
    rows, timeouts = [], []
    with open(result_file) as f:
        for line in f:
            if not (line.startswith("LOG ") or line.startswith("TIMEOUT ")):
                continue
            kind, *parts = line.split()
            fields = dict(part.split("=", 1) for part in parts)
            entry = {
                "p": int(fields["num_ranks"]),
                "n": int(fields["size"]),
                "algorithm": fields["name"],
            }
            entry["local size"] = entry["n"] // math.isqrt(entry["p"])
            if kind == "LOG":
                entry["time (ms)"] = int(fields["duration_us"]) / 1000
                rows.append(entry)
            else:
                timeouts.append(entry)
    return rows, timeouts


def make_plot(args):
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    rows, timeouts = parse_results(args.result_file)
    if not rows:
        sys.exit(f"No measurements found in {args.result_file}")
    df = pd.DataFrame(rows)

    summary = df.groupby(["local size", "algorithm", "p"])["time (ms)"].median().unstack("p")
    print("Median running time (ms):")
    print(summary.round(2).to_string())

    grid = sns.relplot(
        data=df,
        kind="line",
        x="p",
        y="time (ms)",
        hue="algorithm",
        hue_order=[a for a in ALGORITHMS if a in set(df["algorithm"])],
        col="local size",
        marker="o",
        estimator="median",
        errorbar=("pi", 50),
        facet_kws={"sharey": False},
        height=3.5,
    )
    ps = sorted(df["p"].unique())
    for local_size, ax in grid.axes_dict.items():
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        # reference: work per process grows with sqrt(p)
        base = df[(df["local size"] == local_size) & (df["p"] == ps[0])]["time (ms)"]
        if not base.empty:
            t0 = base.median()
            ax.plot(ps, [t0 * math.sqrt(p / ps[0]) for p in ps], "k--", lw=1)
        for t in timeouts:
            if t["local size"] == local_size:
                ax.annotate(f"{t['algorithm']} timed out", xy=(t["p"], 0.95),
                            xycoords=("data", "axes fraction"), fontsize=7,
                            rotation=90, va="top")
    grid.set_titles("local block {col_name} × {col_name}")
    grid.set_axis_labels("number of processes p", "running time (ms)")
    grid.figure.suptitle(
        "Matrix multiplication, weak scaling (dashed: work per process ∝ √p)", y=1.04
    )
    grid.savefig(args.output, bbox_inches="tight")
    print(f"\nPlot written to {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the benchmark")
    run.add_argument("output_file", help="file to write the measurements to")
    run.add_argument("--build-dir", default="build", help="build directory (default: build)")
    run.add_argument(
        "--ranks", type=int, nargs="+", default=default_ranks(),
        help="numbers of processes, must be square numbers "
             f"(default on this machine: {' '.join(map(str, default_ranks()))})",
    )
    run.add_argument(
        "--local-sizes", type=int, nargs="+", default=[100, 200, 400],
        help="side lengths of the local blocks (default: 100 200 400)",
    )
    run.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    run.add_argument("--runs", type=int, default=5, help="measured runs per configuration (default: 5)")
    run.add_argument(
        "--timeout", type=float, default=60,
        help="timeout per configuration in seconds (default: 60)",
    )

    plot = sub.add_parser("plot", help="plot the measurements")
    plot.add_argument("result_file", help="file with the measurements")
    plot.add_argument("--output", default="plot.pdf", help="output file (default: plot.pdf)")

    args = parser.parse_args()
    if args.command == "run":
        run_experiment(args)
    else:
        make_plot(args)


if __name__ == "__main__":
    main()
