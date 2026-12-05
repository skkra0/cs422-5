import csv
import statistics

import matplotlib
# the default macOS GUI backend makes forked ranks segfault once a figure has been drawn
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import algorithms.allgather as allgather
import algorithms.broadcast as broadcast
from bench import run_test, size_label

KB = 1024
MB = 1024 * KB

ALLGATHER = {
    "Ring": allgather.ring,
    "Recursive doubling": allgather.recursive_double,
    "Swing": allgather.swing,
}
BROADCAST = {
    "Binary tree": broadcast.binary_tree,
    "Binomial tree": broadcast.binomial_tree,
}

SIZES = [KB * 2**i for i in range(15)]  # 1KB to 16MB
MEDIUM_NPROC = 8
MEDIUM_SIZE = 1 * MB
ALLGATHER_NPROCS = [2, 4, 8, 16]
BROADCAST_NPROCS = list(range(2, 17))
REPEATS = 3

def time_ms(fn, nproc, size):
    return statistics.median(run_test(nproc, size, fn) for _ in range(REPEATS))


def save_csv(path, x_name, xs, results):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([x_name, *results])
        writer.writerows(zip(xs, *results.values()))


def plot_vs_size(name, algorithms):
    results = {label: [time_ms(fn, MEDIUM_NPROC, s) for s in SIZES] for label, fn in algorithms.items()}
    save_csv(f"results/{name.lower()}_size.csv", "size_bytes", SIZES, results)

    plt.figure()
    for label, times in results.items():
        plt.plot(SIZES, times, marker="o", label=label)
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks(SIZES[::2], [size_label(s) for s in SIZES[::2]])
    plt.xlabel("Message size")
    plt.ylabel("Completion time (ms)")
    plt.title(f"{name}: {MEDIUM_NPROC} ranks")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"results/{name.lower()}_size.png", dpi=150)
    plt.close()


def plot_vs_nproc(name, algorithms, nprocs):
    results = {label: [time_ms(fn, n, MEDIUM_SIZE) for n in nprocs] for label, fn in algorithms.items()}
    save_csv(f"results/{name.lower()}_nproc.csv", "nproc", nprocs, results)

    plt.figure()
    for label, times in results.items():
        plt.plot(nprocs, times, marker="o", label=label)
    plt.xticks(nprocs)
    plt.xlabel("Number of ranks")
    plt.ylabel("Completion time (ms)")
    plt.title(f"{name}: {size_label(MEDIUM_SIZE)} message")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"results/{name.lower()}_nproc.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    plot_vs_size("AllGather", ALLGATHER)
    plot_vs_size("Broadcast", BROADCAST)
    plot_vs_nproc("AllGather", ALLGATHER, ALLGATHER_NPROCS)
    plot_vs_nproc("Broadcast", BROADCAST, BROADCAST_NPROCS)
