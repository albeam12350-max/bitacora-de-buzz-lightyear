#!/usr/bin/env python3
"""Run or plot the two MNIST retention experiments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
METHODS = ("random_restarts", "snapshots", "repulsive")
sys.path.insert(0, str(SRC))

import common  # noqa: E402


def experiment1(method: str, population: int, device: str) -> None:
    """Train one method/population and adapt each checkpoint to B and C."""
    import adapt_b
    import eval_c
    import train_a

    cfg = common.load_config(method)
    cfg["runtime"]["device"] = device
    train_a.run_population(cfg, method, population)
    adapt_b.run_population(cfg, method, population)
    eval_c.run_population(cfg, method, population, "principal")


def consolidate_experiment1() -> pd.DataFrame:
    """Merge raw A/B/C JSON files into results/merged.csv."""
    key = ["method", "population", "index"]

    def read_raw(subdir: str) -> pd.DataFrame:
        rows = []
        for path in sorted((RESULTS / subdir).glob("*.json")):
            rows.extend(json.loads(path.read_text(encoding="utf-8")))
        return pd.DataFrame(rows)

    a = read_raw("a_metrics_raw")
    b = read_raw("b_selection_raw")
    c = read_raw("c_blind_raw")
    if a.empty or b.empty or c.empty:
        raise RuntimeError("Missing raw results. Run experiment1 for the desired populations first.")

    merged = a[key + ["acc_a_val", "acc_a_test", "trajectory_id", "gen_cost_sec"]]
    merged = merged.merge(
        b[key + ["auc_b", "b_final", "a_retention_final", "a_retention_drop_pp"]],
        on=key,
    )
    c_table = c[key + ["auc_c", "c_final", "a_retention_final", "steps_to_thr"]].rename(
        columns={"a_retention_final": "a_retention_final_c"}
    )
    merged = merged.merge(c_table, on=key)
    RESULTS.mkdir(exist_ok=True)
    merged.to_csv(RESULTS / "merged.csv", index=False)
    print(f"Saved {len(merged)} rows to {RESULTS / 'merged.csv'}")
    return merged


def experiment2(start: int, count: int, device: str) -> None:
    """Run the B/C-only train-to-target experiment with EWC."""
    import target_corr

    cfg = common.load_config("target_corr")
    cfg["runtime"]["device"] = device
    dev = common.resolve_device(device)
    paths = common.out_paths(cfg)
    records = []
    for model_index in range(start, start + count):
        seed = common.derive_seed("target_corr", model_index, cfg["population"]["base_seed"])
        started = time.time()
        state_a, info_a = target_corr.train_to_target_a(cfg, dev, seed)
        result_b = target_corr.ewc_adapt_to_target(cfg, dev, state_a, cfg["data"]["angle_b"])
        result_c = target_corr.ewc_adapt_to_target(cfg, dev, state_a, cfg["data"]["angle_c"])
        record = {
            "model": model_index,
            "seed": seed,
            "acc_a": info_a["acc_a"],
            "steps_a": info_a["steps_a"],
            "reached_a": info_a["reached_a"],
            "retention_a_after_b": result_b["retention_a"],
            "retention_a_after_c": result_c["retention_a"],
            "b_acc_reached": result_b["target_acc_reached"],
            "b_steps": result_b["steps_to_target"],
            "b_reached": result_b["reached"],
            "c_acc_reached": result_c["target_acc_reached"],
            "c_steps": result_c["steps_to_target"],
            "c_reached": result_c["reached"],
            "cost_sec": time.time() - started,
        }
        records.append(record)
        print(
            f"model={model_index} retA|B={record['retention_a_after_b']:.3f} "
            f"retA|C={record['retention_a_after_c']:.3f}"
        )

    output = paths["results"] / "target_corr_raw" / f"chunk_{start:04d}_{count}.json"
    common.write_json(output, records)
    print(f"Saved {output}")


def aggregate_experiment2() -> pd.DataFrame:
    rows = []
    for path in sorted((RESULTS / "target_corr_raw").glob("chunk_*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise RuntimeError("No target_corr chunks found. Run experiment2 first.")
    data = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
    if data["model"].duplicated().any():
        raise RuntimeError("Duplicate model indices in target_corr chunks")
    data.to_parquet(RESULTS / "target_corr.parquet", index=False)
    print(f"Saved {len(data)} rows to {RESULTS / 'target_corr.parquet'}")
    return data


def correlation(x, y) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pearson = float(np.corrcoef(x, y)[0, 1])
    rank_x = pd.Series(x).rank().to_numpy()
    rank_y = pd.Series(y).rank().to_numpy()
    spearman = float(np.corrcoef(rank_x, rank_y)[0, 1])
    return pearson, spearman


def plots() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)

    merged = pd.read_csv(RESULTS / "merged.csv")
    colors = {"random_restarts": "#1f77b4", "repulsive": "#d62728", "snapshots": "#2ca02c"}
    labels = {"random_restarts": "Random restarts", "repulsive": "Repulsive ensembles", "snapshots": "Snapshot ensembles"}
    x_col, y_col = "a_retention_final", "a_retention_final_c"
    pearson, _ = correlation(merged[x_col], merged[y_col])

    fig, ax = plt.subplots(figsize=(7, 7))
    for method in METHODS:
        group = merged[merged["method"] == method]
        r_method, _ = correlation(group[x_col], group[y_col])
        ax.scatter(group[x_col], group[y_col], s=28, alpha=0.58, color=colors[method],
                   edgecolors="none", label=f"{labels[method]} (r={r_method:.3f})")
    lo = float(min(merged[x_col].min(), merged[y_col].min()))
    hi = float(max(merged[x_col].max(), merged[y_col].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6, label="Igual retencion (y=x)")
    ax.annotate(f"Pearson global r={pearson:.3f}\nn={len(merged)}", (0.03, 0.97),
                xycoords="axes fraction", va="top",
                bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    ax.set_xlabel("Retencion de A despues de aprender B (45 grados)")
    ax.set_ylabel("Retencion de A despues de aprender C (90 grados)")
    ax.set_title("Consistencia de la retencion ante dos tareas destino")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(FIGURES / "retention_experiment1.png", dpi=180)
    plt.close(fig)

    target_path = RESULTS / "target_corr.parquet"
    target = pd.read_parquet(target_path)
    x = target["retention_a_after_b"]
    y = target["retention_a_after_c"]
    pearson, spearman = correlation(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, s=30, alpha=0.65, color="#4c72b0", edgecolors="none")
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, slope * xs + intercept, color="#c44e52", label="Ajuste lineal")
    ax.annotate(f"Pearson r={pearson:.3f}\nSpearman={spearman:.3f}\nn={len(target)}",
                (0.03, 0.97), xycoords="axes fraction", va="top",
                bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    ax.set_xlabel("Retencion de A despues de aprender B con EWC")
    ax.set_ylabel("Retencion de A despues de aprender C con EWC")
    ax.set_title("Retencion al alcanzar una condicion comparable")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "retention_experiment2.png", dpi=180)
    plt.close(fig)
    print(f"Saved plots to {FIGURES}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    sub = parser.add_subparsers(dest="command", required=True)

    exp1 = sub.add_parser("experiment1")
    exp1.add_argument("--method", required=True, choices=METHODS)
    exp1.add_argument("--population", required=True, type=int)
    sub.add_parser("consolidate1")

    exp2 = sub.add_parser("experiment2")
    exp2.add_argument("--start", type=int, default=0)
    exp2.add_argument("--count", type=int, default=10)
    sub.add_parser("aggregate2")
    sub.add_parser("plots")

    args = parser.parse_args()
    if args.command == "experiment1":
        experiment1(args.method, args.population, args.device)
    elif args.command == "consolidate1":
        consolidate_experiment1()
    elif args.command == "experiment2":
        experiment2(args.start, args.count, args.device)
    elif args.command == "aggregate2":
        aggregate_experiment2()
    else:
        plots()


if __name__ == "__main__":
    main()
