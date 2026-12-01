"""train_a.py - Generacion de checkpoints A por los 3 metodos (seccion 4).

Metodos:
  1. random_restarts : N modelos desde semillas de init independientes.
  2. snapshots       : trayectorias con LR ciclico; 1 snapshot por ciclo.
  3. repulsive       : poblacion entrenada con CE_A + lambda * repulsion sobre X_ref.

Unidad de paralelizacion en HPC: UNA poblacion de UN metodo por job
  python train_a.py --method <m> --population <P>

Cada checkpoint guarda: pesos, estado del optimizador, semilla, historial,
accuracy/loss A (val y test), logits de referencia y metadatos (incl.
trajectory_id como unidad de agrupacion) y el coste de generacion.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import common
import data as data_mod
import diversity
from models import build_model, build_optimizer, evaluate, reference_logits


# ---------------------------------------------------------------------------
# Entrenamiento de un unico modelo (random restarts)
# ---------------------------------------------------------------------------
def train_single(cfg, device, loader, x_val, y_val, init_seed, epochs, rule, fixed_epoch):
    """Entrena un MLP en A. Devuelve (state_dict_elegido, optimizer, history)."""
    common.set_all_seeds(init_seed)
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(cfg["train_a"], model)

    history = {"epoch": [], "val_acc": [], "val_loss": []}
    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        va, vl = evaluate(model, x_val, y_val, device)
        history["epoch"].append(ep)
        history["val_acc"].append(va)
        history["val_loss"].append(vl)
        if rule == "best_val" and va > best_acc:
            best_acc, best_state = va, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if rule == "fixed_epoch" and ep == fixed_epoch:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:  # fixed_epoch mas alla de epochs: usar el final
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, optimizer, history


# ---------------------------------------------------------------------------
# LR ciclico (snapshots)
# ---------------------------------------------------------------------------
def _cosine_cyclic_lr(step, steps_per_cycle, lr_max):
    """LR coseno descendente dentro del ciclo (reinicia a lr_max cada ciclo)."""
    t = (step % steps_per_cycle) / max(1, steps_per_cycle)
    return 0.5 * lr_max * (1.0 + math.cos(math.pi * t))


def train_snapshots(cfg, device, loader, x_val, y_val, init_seed):
    """Una trayectoria con LR ciclico. Devuelve lista de (state, optimizer_state, history)."""
    s = cfg["snapshots"]
    common.set_all_seeds(init_seed)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=s["lr_max"])

    steps_per_cycle = len(loader) * s["cycle_epochs"]
    snapshots = []
    history = {"epoch": [], "val_acc": [], "val_loss": []}
    step = 0
    for cycle in range(s["n_cycles"]):
        for _ in range(s["cycle_epochs"]):
            model.train()
            for xb, yb in loader:
                for g in optimizer.param_groups:
                    g["lr"] = _cosine_cyclic_lr(step, steps_per_cycle, s["lr_max"])
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                F.cross_entropy(model(xb), yb).backward()
                optimizer.step()
                step += 1
        va, vl = evaluate(model, x_val, y_val, device)
        history["epoch"].append((cycle + 1) * s["cycle_epochs"])
        history["val_acc"].append(va)
        history["val_loss"].append(vl)
        snapshots.append((
            {k: v.cpu().clone() for k, v in model.state_dict().items()},
            optimizer.state_dict(),
            {"val_acc": va, "val_loss": vl, "cycle": cycle},
        ))
    return snapshots, history


# ---------------------------------------------------------------------------
# Repulsive functional ensemble
# ---------------------------------------------------------------------------
def train_repulsive(cfg, device, loader, x_val, y_val, x_ref, init_seed):
    """Entrena pop_size miembros con CE_A + lambda*repulsion sobre X_ref."""
    r = cfg["repulsive"]
    T = cfg["diversity"]["temperature"]
    common.set_all_seeds(init_seed)
    members = nn.ModuleList([build_model(cfg) for _ in range(r["pop_size"])]).to(device)
    optimizer = torch.optim.Adam(members.parameters(), lr=cfg["train_a"]["lr"])
    x_ref = x_ref.to(device)

    ref_bs = min(256, x_ref.shape[0])
    g_ref = torch.Generator().manual_seed(init_seed + 1)
    history = {"epoch": [], "val_acc_mean": []}
    for ep in range(1, cfg["train_a"]["epochs"] + 1):
        for m in members:
            m.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            ridx = torch.randperm(x_ref.shape[0], generator=g_ref)[:ref_bs]
            xr = x_ref[ridx]
            optimizer.zero_grad()
            ce = torch.stack([F.cross_entropy(m(xb), yb) for m in members]).mean()
            probs = [diversity.softmax_T(m(xr), T) for m in members]
            pair_idx = None
            if r["pairs_per_step"] > 0:
                pair_idx = _sample_pairs(r["pop_size"], r["pairs_per_step"], g_ref)
            rep = diversity.repulsion_loss(probs, r["similarity"], pair_idx)
            (ce + r["lambda_div"] * rep).backward()
            optimizer.step()
        accs = [evaluate(m, x_val, y_val, device)[0] for m in members]
        history["epoch"].append(ep)
        history["val_acc_mean"].append(sum(accs) / len(accs))

    out = []
    for m in members:
        va, vl = evaluate(m, x_val, y_val, device)
        out.append((
            {k: v.cpu().clone() for k, v in m.state_dict().items()},
            {"val_acc": va, "val_loss": vl},
        ))
    return out, history


def _sample_pairs(n, k, generator):
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    perm = torch.randperm(len(all_pairs), generator=generator)[:k]
    return [all_pairs[p] for p in perm.tolist()]


# ---------------------------------------------------------------------------
# Orquestacion por poblacion
# ---------------------------------------------------------------------------
def _save(cfg, paths, method, population, index, init_seed, data_seed, traj_id,
          model_state, optim_state, history, x_val, y_val, x_test, y_test, x_ref,
          device, gen_cost):
    """Construye un modelo desde state, evalua A y guarda el checkpoint."""
    model = build_model(cfg).to(device)
    model.load_state_dict(model_state)
    acc_val, loss_val = evaluate(model, x_val, y_val, device)
    acc_test, _ = evaluate(model, x_test, y_test, device)
    ref_log = reference_logits(model, x_ref, device)

    meta = common.CheckpointMeta(
        method=method, population=population, index=index, init_seed=init_seed,
        data_seed=data_seed, trajectory_id=traj_id, acc_a_val=acc_val,
        acc_a_test=acc_test, loss_a_val=loss_val, epochs=cfg["train_a"]["epochs"],
        gen_cost_sec=gen_cost,
    )
    ckpt_dir = paths["checkpoints"] / method / f"pop{population}"
    path = ckpt_dir / f"ckpt_{index:03d}.pt"
    # Reconstruir optimizador solo para persistir su estado si se provee.
    opt = None
    if optim_state is not None:
        opt = build_optimizer(cfg["train_a"], model)
        try:
            opt.load_state_dict(optim_state)
        except Exception:
            opt = None
    common.save_checkpoint(path, model, opt, meta, history, ref_log)
    return meta.to_dict()


def run_population(cfg, method, population):
    device = common.resolve_device(cfg["runtime"]["device"])
    paths = common.out_paths(cfg)
    angle_a = cfg["data"]["angle_a"]
    data_seed = cfg["train_a"]["data_seed"]

    loader = data_mod.get_dataloader(cfg, angle_a, "train", cfg["train_a"]["batch_size"], data_seed)
    x_val, y_val = data_mod.get_tensors(cfg, angle_a, "val")
    x_test, y_test = data_mod.get_tensors(cfg, angle_a, "test")
    x_ref = data_mod.get_reference_set(cfg, angle_a)

    kind = cfg["method"]["kind"]
    records = []

    if kind == "random_restarts":
        n = cfg["population"]["n_models"]
        for i in range(n):
            init_seed = common.derive_seed(method, population, i, cfg["population"]["base_seed"])
            t0 = time.time()
            model, opt, hist = train_single(
                cfg, device, loader, x_val, y_val, init_seed,
                cfg["train_a"]["epochs"], cfg["train_a"]["checkpoint_rule"],
                cfg["train_a"]["fixed_epoch"],
            )
            cost = time.time() - t0
            state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            records.append(_save(cfg, paths, method, population, i, init_seed, data_seed, -1,
                                 state, opt.state_dict(), hist, x_val, y_val, x_test, y_test,
                                 x_ref, device, cost))
            print(f"[{method} pop{population}] modelo {i+1}/{n} val_acc={records[-1]['acc_a_val']:.4f} ({cost:.1f}s)")

    elif kind == "snapshots":
        s = cfg["snapshots"]
        idx = 0
        for traj in range(s["n_trajectories"]):
            init_seed = common.derive_seed(method, population, "traj", traj, cfg["population"]["base_seed"])
            t0 = time.time()
            snaps, hist = train_snapshots(cfg, device, loader, x_val, y_val, init_seed)
            cost = (time.time() - t0) / len(snaps)
            for state, opt_state, snap_hist in snaps:
                records.append(_save(cfg, paths, method, population, idx, init_seed, data_seed, traj,
                                     state, opt_state, {**hist, "snapshot": snap_hist},
                                     x_val, y_val, x_test, y_test, x_ref, device, cost))
                print(f"[{method} pop{population}] traj{traj} snap{snap_hist['cycle']} "
                      f"idx{idx} val_acc={records[-1]['acc_a_val']:.4f}")
                idx += 1

    elif kind == "repulsive":
        r = cfg["repulsive"]
        idx = 0
        for rnd in range(r["n_rounds"]):
            init_seed = common.derive_seed(method, population, "round", rnd, cfg["population"]["base_seed"])
            t0 = time.time()
            members, hist = train_repulsive(cfg, device, loader, x_val, y_val, x_ref, init_seed)
            cost = (time.time() - t0) / len(members)
            for state, mem_hist in members:
                records.append(_save(cfg, paths, method, population, idx, init_seed, data_seed, rnd,
                                     state, None, {**hist, "member": mem_hist},
                                     x_val, y_val, x_test, y_test, x_ref, device, cost))
                print(f"[{method} pop{population}] round{rnd} idx{idx} "
                      f"val_acc={records[-1]['acc_a_val']:.4f}")
                idx += 1
    else:
        raise ValueError(f"Metodo desconocido: {kind}")

    # Registrar metricas A por poblacion a JSON (stats.py las consolida a parquet).
    out = paths["results"] / "a_metrics_raw" / f"{method}_pop{population}.json"
    common.write_json(out, records)
    print(f"[{method} pop{population}] guardados {len(records)} checkpoints -> {out}")
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["random_restarts", "snapshots", "repulsive"])
    ap.add_argument("--population", type=int, default=None, help="indice de poblacion; omitir para todas")
    ap.add_argument("--device", default=None, help="cpu|cuda|mps|auto (override de config)")
    args = ap.parse_args()

    cfg = common.load_config(args.method)
    if args.device:
        cfg["runtime"]["device"] = args.device

    pops = [args.population] if args.population is not None else range(cfg["population"]["n_populations"])
    for p in pops:
        run_population(cfg, args.method, p)


if __name__ == "__main__":
    main()
