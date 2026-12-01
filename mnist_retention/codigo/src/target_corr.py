"""target_corr.py - Experimento de correlacion train-to-target con EWC.

Para cada modelo (semilla independiente):
  1. Entrenar A (0 grados) hasta accuracy val >= target_acc (90), tope max_updates_a.
  2. Desde pesos A: EWC-adaptar a B (45) hasta B val >= target; medir retencion A.
  3. Desde los MISMOS pesos A: EWC-adaptar a C (90) hasta C val >= target; medir
     retencion A.
  4. Desde los MISMOS pesos A: EWC-adaptar a D (espejo) hasta D val >= target;
     medir retencion A.
Se registra, por modelo: retencion_A|B, retencion_A|C, retencion_A|D, pasos a
objetivo y si se alcanzo en cada destino.

La pregunta cientifica: ¿correlaciona la retencion de A entre distintos destinos
(B rotacion suave, C rotacion fuerte, D simetria de espejo)? Es decir, ¿es la
retencion una propiedad del minimo que transfiere entre tareas destino?

Uso:
  python target_corr.py run --start 0 --count 10   # chunk de 10 modelos (HPC paralelo)
  python target_corr.py aggregate                  # junta chunks, correlaciones + scatters
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import common

# NOTA: torch y los modulos que dependen de torch (data/ewc/models) se importan
# de forma PEREZOSA dentro de run()/las funciones de entrenamiento. Asi aggregate()
# (solo lee JSON y grafica) puede correr en el nodo de login sin torch instalado.


def train_to_target_a(cfg, device, seed):
    """Entrena A desde una semilla hasta accuracy val >= target_acc (o tope)."""
    import torch.nn.functional as F
    import data as data_mod
    from models import build_model, build_optimizer, evaluate

    tc = cfg["target"]
    angle_a = cfg["data"]["angle_a"]
    common.set_all_seeds(seed)
    model = build_model(cfg).to(device)
    opt = build_optimizer(cfg["train_a"], model)
    loader = data_mod.get_dataloader(cfg, angle_a, "train", cfg["train_a"]["batch_size"],
                                     cfg["train_a"]["data_seed"])
    xv, yv = data_mod.get_tensors(cfg, angle_a, "val")
    stream = itertools.cycle(loader)

    target, every, cap = tc["target_acc"], tc["eval_every"], tc["max_updates_a"]
    step, acc = 0, evaluate(model, xv, yv, device)[0]
    while step < cap and acc < target:
        xb, yb = next(stream)
        xb, yb = xb.to(device), yb.to(device)
        model.train(); opt.zero_grad()
        F.cross_entropy(model(xb), yb).backward(); opt.step()
        step += 1
        if step % every == 0:
            acc = evaluate(model, xv, yv, device)[0]
    state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return state, {"acc_a": acc, "steps_a": step, "reached_a": bool(acc >= target)}


def ewc_adapt_to_target(cfg, device, state_a, target_angle):
    """EWC-adapta desde pesos A hacia target_angle hasta target_acc; mide retencion A."""
    import torch.nn.functional as F
    import data as data_mod
    import ewc as ewc_mod
    from models import build_model, build_optimizer, evaluate

    tc, ew = cfg["target"], cfg["ewc"]
    angle_a = cfg["data"]["angle_a"]

    # Fisher sobre A + ancla = pesos A.
    fisher = ewc_mod.compute_fisher(cfg, state_a, angle_a, device, ew["fisher_samples"],
                                    batch_size=cfg["adapt_b"]["batch_size"],
                                    data_seed=cfg["train_a"]["data_seed"])
    anchor = ewc_mod.clone_anchor(state_a)

    model = build_model(cfg).to(device)
    model.load_state_dict(state_a)
    opt = build_optimizer(cfg["adapt_b"], model)
    loader = data_mod.get_dataloader(cfg, target_angle, "train", cfg["adapt_b"]["batch_size"],
                                     cfg["adapt_b"]["data_seed"])
    xv_t, yv_t = data_mod.get_tensors(cfg, target_angle, "val")
    xv_a, yv_a = data_mod.get_tensors(cfg, angle_a, "val")
    stream = itertools.cycle(loader)

    target, every, cap = tc["target_acc"], tc["eval_every"], tc["max_updates_adapt"]
    lam = ew["lambda"]
    step, acc_t = 0, evaluate(model, xv_t, yv_t, device)[0]
    while step < cap and acc_t < target:
        xb, yb = next(stream)
        xb, yb = xb.to(device), yb.to(device)
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss = loss + 0.5 * lam * ewc_mod.ewc_penalty(model, fisher, anchor, device)
        loss.backward(); opt.step()
        step += 1
        if step % every == 0:
            acc_t = evaluate(model, xv_t, yv_t, device)[0]
    ret_a = evaluate(model, xv_a, yv_a, device)[0]
    return {
        "target_acc_reached": acc_t,
        "steps_to_target": step,
        "reached": bool(acc_t >= target),
        "retention_a": ret_a,
    }


def run(cfg, start, count):
    device = common.resolve_device(cfg["runtime"]["device"])
    paths = common.out_paths(cfg)
    angle_b, angle_c = cfg["data"]["angle_b"], cfg["data"]["angle_c"]
    angle_d = cfg["data"].get("angle_d", "mirror_h")   # tarea D (espejo)
    base_seed = cfg["population"]["base_seed"]

    records = []
    for i in range(start, start + count):
        seed = common.derive_seed("target_corr", i, base_seed)
        t0 = time.time()
        state_a, info_a = train_to_target_a(cfg, device, seed)
        res_b = ewc_adapt_to_target(cfg, device, state_a, angle_b)
        res_c = ewc_adapt_to_target(cfg, device, state_a, angle_c)
        res_d = ewc_adapt_to_target(cfg, device, state_a, angle_d)
        rec = {
            "model": i, "seed": seed,
            "acc_a": info_a["acc_a"], "steps_a": info_a["steps_a"], "reached_a": info_a["reached_a"],
            "retention_a_after_b": res_b["retention_a"],
            "retention_a_after_c": res_c["retention_a"],
            "retention_a_after_d": res_d["retention_a"],
            "b_acc_reached": res_b["target_acc_reached"], "b_steps": res_b["steps_to_target"],
            "b_reached": res_b["reached"],
            "c_acc_reached": res_c["target_acc_reached"], "c_steps": res_c["steps_to_target"],
            "c_reached": res_c["reached"],
            "d_acc_reached": res_d["target_acc_reached"], "d_steps": res_d["steps_to_target"],
            "d_reached": res_d["reached"],
            "cost_sec": time.time() - t0,
        }
        records.append(rec)
        print(f"[target_corr m{i}] accA={rec['acc_a']:.3f}({rec['steps_a']}st) | "
              f"retA|B={rec['retention_a_after_b']:.3f}(B={rec['b_acc_reached']:.3f},{rec['b_steps']}st) | "
              f"retA|C={rec['retention_a_after_c']:.3f}(C={rec['c_acc_reached']:.3f},{rec['c_steps']}st) | "
              f"retA|D={rec['retention_a_after_d']:.3f}(D={rec['d_acc_reached']:.3f},{rec['d_steps']}st) "
              f"[{rec['cost_sec']:.1f}s]")

    out = paths["results"] / "target_corr_raw" / f"chunk_{start:04d}_{count}.json"
    common.write_json(out, records)
    print(f"[target_corr] {len(records)} modelos -> {out}")
    return records


def aggregate(cfg):
    import json
    import numpy as np
    paths = common.out_paths(cfg)
    raw = paths["results"] / "target_corr_raw"
    rows = []
    for f in sorted(raw.glob("chunk_*.json")):
        rows.extend(json.loads(f.read_text()))
    if not rows:
        print("[aggregate] no hay chunks en target_corr_raw/")
        return {}

    import pandas as pd
    df = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
    # Guardar tabla consolidada.
    try:
        df.to_parquet(paths["results"] / "target_corr.parquet", index=False)
    except Exception:
        df.to_csv(paths["results"] / "target_corr.csv", index=False)

    x = df["retention_a_after_b"].values
    y = df["retention_a_after_c"].values
    r = float(np.corrcoef(x, y)[0, 1]) if len(df) > 1 else float("nan")

    # Correlacion de Spearman (rangos) como robustez.
    def _spearman(a, b):
        ra = pd.Series(a).rank().values
        rb = pd.Series(b).rank().values
        return float(np.corrcoef(ra, rb)[0, 1])
    rho = _spearman(x, y) if len(df) > 1 else float("nan")

    # Bootstrap IC95 de Pearson.
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(5000):
        idx = rng.integers(0, len(df), len(df))
        if np.std(x[idx]) > 0 and np.std(y[idx]) > 0:
            boots.append(np.corrcoef(x[idx], y[idx])[0, 1])
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else [float("nan")] * 2

    summary = {
        "n_models": int(len(df)),
        "pearson_r": r, "pearson_ci95": ci, "spearman_rho": rho,
        "retention_a_after_b": {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())},
        "retention_a_after_c": {"mean": float(y.mean()), "std": float(y.std()), "min": float(y.min()), "max": float(y.max())},
        "a_reached_all": bool(df["reached_a"].all()),
        "b_reached_frac": float(df["b_reached"].mean()),
        "c_reached_frac": float(df["c_reached"].mean()),
        "acc_a_mean": float(df["acc_a"].mean()),
    }

    # --- Tarea D (espejo): pares de correlacion si la columna esta presente ---
    has_d = "retention_a_after_d" in df.columns and df["retention_a_after_d"].notna().any()
    if has_d:
        z = df["retention_a_after_d"].values

        def _pearson(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else float("nan")

        summary["retention_a_after_d"] = {
            "mean": float(z.mean()), "std": float(z.std()),
            "min": float(z.min()), "max": float(z.max()),
        }
        summary["d_reached_frac"] = float(df["d_reached"].mean())
        summary["pairwise_pearson"] = {
            "B_C": _pearson(x, y),
            "B_D": _pearson(x, z),
            "C_D": _pearson(y, z),
        }
        summary["pairwise_spearman"] = {
            "B_C": _spearman(x, y),
            "B_D": _spearman(x, z),
            "C_D": _spearman(y, z),
        }

    common.write_json(paths["results"] / "target_corr_summary.json", summary)
    print(f"[aggregate] n={summary['n_models']} Pearson r={r:.3f} "
          f"CI95={ci} Spearman={rho:.3f}")
    print(f"  retA|B mean={x.mean():.3f}  retA|C mean={y.mean():.3f}  "
          f"B_reached={summary['b_reached_frac']:.0%} C_reached={summary['c_reached_frac']:.0%}")
    if has_d:
        pw = summary["pairwise_pearson"]
        print(f"  retA|D mean={df['retention_a_after_d'].mean():.3f}  "
              f"D_reached={summary['d_reached_frac']:.0%}")
        print(f"  Pearson pares: B-C={pw['B_C']:.3f}  B-D={pw['B_D']:.3f}  C-D={pw['C_D']:.3f}")

    _plot(df, r, rho, paths)
    if has_d:
        _plot_pairwise_d(df, summary, paths)
    return summary


def _plot(df, r, rho, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    x = df["retention_a_after_b"]; y = df["retention_a_after_c"]
    ax.scatter(x, y, s=30, alpha=0.6, color="#4c72b0", edgecolors="none")
    lo = float(min(x.min(), y.min())); hi = float(max(x.max(), y.max()))
    pad = 0.02 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, alpha=0.6, label="y = x")
    # recta de regresion
    import numpy as np
    if len(df) > 1 and x.std() > 0:
        m, b = np.polyfit(x, y, 1)
        xs = np.array([lo - pad, hi + pad])
        ax.plot(xs, m * xs + b, color="#c44e52", lw=1.5, label=f"ajuste (pendiente={m:.2f})")
    ax.set_xlabel("Retencion de A tras aprender B (45) con EWC")
    ax.set_ylabel("Retencion de A tras aprender C (90) con EWC")
    ax.set_title("Train-to-target 90±2: retencion de A, B vs C (EWC)")
    ax.annotate(f"Pearson r = {r:.3f}\nSpearman = {rho:.3f}\nn = {len(df)}",
                xy=(0.03, 0.97), xycoords="axes fraction", va="top",
                fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    fig_dir = paths["figures"]
    out = fig_dir / "target_corr_retentionA_B_vs_C.png"
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"[plot] -> {out}")


def _plot_pairwise_d(df, summary, paths):
    """Scatters de pares de retencion (B-C, B-D, C-D) + barras de retencion media."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cols = {
        "B (45)": df["retention_a_after_b"].values,
        "C (90)": df["retention_a_after_c"].values,
        "D (espejo)": df["retention_a_after_d"].values,
    }
    pairs = [("B (45)", "C (90)", "B_C"), ("B (45)", "D (espejo)", "B_D"),
             ("C (90)", "D (espejo)", "C_D")]
    pw = summary["pairwise_pearson"]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, (xl, yl, key) in zip(axes[:3], pairs):
        xv, yv = cols[xl], cols[yl]
        ax.scatter(xv, yv, s=28, alpha=0.6, color="#4c72b0", edgecolors="none")
        lo = float(min(xv.min(), yv.min())); hi = float(max(xv.max(), yv.max()))
        pad = 0.02 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, alpha=0.5)
        if len(df) > 1 and np.std(xv) > 0:
            m, b = np.polyfit(xv, yv, 1)
            xs = np.array([lo - pad, hi + pad])
            ax.plot(xs, m * xs + b, color="#c44e52", lw=1.5)
        ax.set_xlabel(f"retencion A | tras {xl}")
        ax.set_ylabel(f"retencion A | tras {yl}")
        ax.set_title(f"{xl} vs {yl}\nPearson r = {pw[key]:.3f}")
        ax.grid(True, alpha=0.3)

    # Barras de retencion media por tarea destino.
    ax = axes[3]
    names = list(cols.keys())
    means = [cols[n].mean() for n in names]
    stds = [cols[n].std() for n in names]
    ax.bar(names, means, yerr=stds, capsize=5,
           color=["#2ca02c", "#c0392b", "#8e44ad"], alpha=0.8)
    ax.set_ylabel("retencion media de A")
    ax.set_title("Retencion de A por tarea destino")
    ax.grid(True, axis="y", alpha=0.3)

    out = paths["figures"] / "target_corr_retentionA_B_C_D.png"
    fig.suptitle(f"Train-to-target 90±2: retencion de A hacia B / C / D (EWC, n={len(df)})",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150)
    print(f"[plot] -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--start", type=int, default=0)
    pr.add_argument("--count", type=int, default=10)
    pr.add_argument("--device", default=None)
    pa = sub.add_parser("aggregate")
    pa.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = common.load_config("target_corr")
    if getattr(args, "device", None):
        cfg["runtime"]["device"] = args.device

    if args.cmd == "run":
        run(cfg, args.start, args.count)
    else:
        aggregate(cfg)


if __name__ == "__main__":
    main()
