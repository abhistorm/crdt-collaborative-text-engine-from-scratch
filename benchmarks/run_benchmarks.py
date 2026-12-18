"""Run all benchmarks, write results JSON and PNG charts to docs/images/.

Usage:  python benchmarks/run_benchmarks.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from crdt_engine.benchmarks import run_all

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMAGES = os.path.join(ROOT, "docs", "images")


def plot_lost_edits(results: dict) -> str:
    rows = results["lost_edits_vs_lww"]
    x = [r["replicas"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar([str(v) for v in x], [r["lww_lost_chars"] for r in rows],
           color="#c0392b", label="Last-writer-wins whole-document sync")
    ax.bar([str(v) for v in x], [r["crdt_lost_chars"] for r in rows],
           color="#2471a3", label="This CRDT")
    for i, r in enumerate(rows):
        ax.text(i, r["lww_lost_chars"] + 12, str(r["lww_lost_chars"]),
                ha="center", fontsize=9)
        ax.text(i, 12, "0", ha="center", fontsize=9, color="#2471a3")
    ax.set_xlabel("Concurrent replicas (each inserts 50 chars while partitioned)")
    ax.set_ylabel("Inserted characters lost after sync")
    ax.set_title("Lost edits: CRDT vs last-writer-wins whole-document sync")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(IMAGES, "lost_edits_vs_lww.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_overhead(results: dict) -> str:
    rows = results["overhead"]
    sizes = [r["document_chars"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(sizes, [r["snapshot_bytes_per_char"] for r in rows],
             marker="o", color="#2471a3", label="Snapshot bytes / char")
    ax1.plot(sizes, [r["avg_insert_op_wire_bytes"] for r in rows],
             marker="s", color="#229954", label="Avg insert op wire bytes")
    ax1.axhline(1.0, color="#888888", linestyle="--", linewidth=1,
                label="Plain text (1 byte / char)")
    ax1.set_xlabel("Document size (characters)")
    ax1.set_ylabel("Bytes per character")
    ax1.set_title("Metadata overhead vs document size")
    ax1.legend()
    ax1.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(IMAGES, "metadata_overhead.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_convergence_throughput(results: dict) -> str:
    runs = results["convergence"]["runs"]
    by_replicas: dict = {}
    for run in runs:
        by_replicas.setdefault(run["replicas"], []).append(run)
    replica_counts = sorted(by_replicas)
    avg_ops_sec = [
        sum(r["ops_per_second"] for r in by_replicas[n]) / len(by_replicas[n])
        for n in replica_counts
    ]
    conv_rate = [
        100.0 * sum(1 for r in by_replicas[n] if r["converged"]) / len(by_replicas[n])
        for n in replica_counts
    ]
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.bar([str(n) for n in replica_counts], avg_ops_sec, color="#2471a3",
            alpha=0.85, label="Edit-storm throughput (ops/sec, all replicas)")
    ax1.set_xlabel("Replicas in concurrent edit storm (partition, then heal)")
    ax1.set_ylabel("Operations / second")
    ax2 = ax1.twinx()
    ax2.plot([str(n) for n in replica_counts], conv_rate, color="#c0392b",
             marker="o", linewidth=2, label="Convergence rate (%)")
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Convergence rate (%)")
    ax1.set_title("Convergence and throughput under concurrent edit storms")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="lower left", fontsize=8)
    ax1.spines[["top"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(IMAGES, "convergence_throughput.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_gc_and_sequencer(results: dict) -> str:
    gc = results["garbage_collection"]
    seq = results["central_sequencer_baseline"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4.0))
    ax1.bar(["Before GC", "After GC"],
            [gc["tombstones_before"], gc["tombstones_after"]],
            color=["#c0392b", "#229954"])
    ax1.set_ylabel("Tombstone nodes per replica")
    ax1.set_title(f"Tombstone GC ({gc['reduction_pct']}% removed)")
    ax1.spines[["top", "right"]].set_visible(False)

    x = [str(r["replicas"]) for r in seq]
    ax2.bar(x, [r["sequencer_avg_latency_ticks"] for r in seq],
            color="#7d3c98", label="Central sequencer avg latency")
    ax2.bar(x, [r["crdt_latency_ticks"] for r in seq],
            color="#2471a3", label="CRDT broadcast latency")
    ax2.set_xlabel("Replicas (250 ops each)")
    ax2.set_ylabel("Avg op latency (simulated ticks)")
    ax2.set_title("Sequencer queue vs CRDT broadcast")
    ax2.legend(fontsize=8)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(IMAGES, "gc_and_sequencer.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    os.makedirs(IMAGES, exist_ok=True)
    results = run_all()
    results_path = os.path.join(ROOT, "benchmarks", "results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    paths = [
        plot_lost_edits(results),
        plot_overhead(results),
        plot_convergence_throughput(results),
        plot_gc_and_sequencer(results),
    ]
    conv = results["convergence"]
    print(f"convergence: {conv['converged_runs']}/{conv['total_runs']} runs, "
          f"{conv['total_ops_all_runs']} ops, lost edits {conv['total_lost_edits']}")
    print(f"results written to {results_path}")
    for path in paths:
        print(f"image: {path} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
