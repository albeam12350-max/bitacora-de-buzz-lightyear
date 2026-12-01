"""adapt_b.py - Seleccion por supervivencia en B (45 grados), seccion 6.

Para cada checkpoint A: clonar pesos A, reiniciar el optimizador y adaptar a B
durante un presupuesto fijo de actualizaciones, midiendo accuracy B y retencion A
en pasos predefinidos. Criterio principal: AUC de accuracy B con restriccion de
retencion A final. El criterio se fija ANTES de mirar C.

El nucleo `adapt_from_weights` es reutilizado por eval_c.py (misma mecanica,
distinto angulo y presupuesto).
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common
import data as data_mod
from models import build_model, build_optimizer, evaluate


def _auc_over_steps(steps: list[int], values: list[float]) -> float:
    """AUC trapezoidal normalizada por el rango de pasos (en [0,1])."""
    if len(steps) < 2:
        return float(values[0]) if values else 0.0
    area = np.trapz(values, steps)
    return float(area / (steps[-1] - steps[0]))


def adapt_from_weights(
    cfg: dict,
    device: torch.device,
    state_a: dict,
    target_angle: int,
    block: dict,
    probe_steps: list[int],
    retention_angles: dict[str, int],
    ewc: dict | None = None,
) -> dict:
    """Adapta un modelo desde pesos A hacia target_angle y mide curvas.

    retention_angles: p.ej. {"a": 0} o {"a": 0, "b": 45} -> accuracy a medir en
    cada paso ademas del angulo objetivo. Devuelve dict con curvas y resumen.

    ewc: si no es None, aplica Elastic Weight Consolidation durante la adaptacion.
    Debe traer {"fisher": dict, "anchor": dict, "lambda": float}. El termino
    (lambda/2)*sum F_i (theta_i - ancla_i)^2 se suma a la CE del objetivo.
    """
    import ewc as ewc_mod  # import local para no crear dependencia circular

    model = build_model(cfg).to(device)
    model.load_state_dict(state_a)
    optimizer = build_optimizer(block, model)  # optimizador REINICIADO

    # Datos objetivo (train/val) y validaciones de retencion.
    loader = data_mod.get_dataloader(cfg, target_angle, "train", block["batch_size"], block["data_seed"])
    xt_val, yt_val = data_mod.get_tensors(cfg, target_angle, "val")
    ret_data = {name: data_mod.get_tensors(cfg, ang, "val") for name, ang in retention_angles.items()}

    stream = itertools.cycle(loader)
    curve_target, curve_ret = [], {name: [] for name in retention_angles}

    def probe():
        acc_t, _ = evaluate(model, xt_val, yt_val, device)
        curve_target.append(acc_t)
        for name, (xv, yv) in ret_data.items():
            curve_ret[name].append(evaluate(model, xv, yv, device)[0])

    step = 0
    probe_set = set(probe_steps)
    if 0 in probe_set:
        probe()  # paso 0 = pesos A sin adaptar
    max_step = max(probe_steps)
    while step < max_step:
        xb, yb = next(stream)
        xb, yb = xb.to(device), yb.to(device)
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        if ewc is not None:
            penalty = ewc_mod.ewc_penalty(model, ewc["fisher"], ewc["anchor"], device)
            loss = loss + 0.5 * ewc["lambda"] * penalty
        loss.backward()
        optimizer.step()
        step += 1
        if step in probe_set:
            probe()

    measured_steps = [s for s in probe_steps]
    out = {
        "probe_steps": measured_steps,
        "target_acc": curve_target,
        "auc_target": _auc_over_steps(measured_steps, curve_target),
        "target_final": curve_target[-1],
    }
    for name in retention_angles:
        out[f"ret_{name}_acc"] = curve_ret[name]
        out[f"ret_{name}_final"] = curve_ret[name][-1]
    return out


def _steps_to_threshold(steps, accs, thr):
    """Primer paso que alcanza el umbral; None si no lo alcanza."""
    for s, a in zip(steps, accs):
        if a >= thr:
            return int(s)
    return None


def run_population(cfg: dict, method: str, population: int) -> list[dict]:
    device = common.resolve_device(cfg["runtime"]["device"])
    paths = common.out_paths(cfg)
    ab = cfg["adapt_b"]
    angle_a, angle_b = cfg["data"]["angle_a"], cfg["data"]["angle_b"]

    ckpt_dir = paths["checkpoints"] / method / f"pop{population}"
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No hay checkpoints en {ckpt_dir}; corre train_a primero.")

    records = []
    for path in ckpts:
        ck = common.load_checkpoint(path)
        state_a = ck["model_state"]
        res = adapt_from_weights(
            cfg, device, state_a, angle_b, ab, ab["probe_steps"], {"a": angle_a}
        )
        rec = {
            "method": method,
            "population": population,
            "index": ck["meta"]["index"],
            "trajectory_id": ck["meta"]["trajectory_id"],
            "acc_a_val": ck["meta"]["acc_a_val"],
            "ckpt": str(path.relative_to(paths["checkpoints"])),
            "auc_b": res["auc_target"],
            "b_final": res["target_final"],
            "a_retention_final": res["ret_a_final"],
            "a_retention_drop_pp": 100.0 * (ck["meta"]["acc_a_val"] - res["ret_a_final"]),
            "b_curve": res["target_acc"],
            "a_retention_curve": res["ret_a_acc"],
            "probe_steps": res["probe_steps"],
        }
        records.append(rec)
        print(f"[adapt_b {method} pop{population}] idx{rec['index']} "
              f"auc_b={rec['auc_b']:.4f} b_final={rec['b_final']:.4f} "
              f"retA_drop={rec['a_retention_drop_pp']:.2f}pp")

    out = paths["results"] / "b_selection_raw" / f"{method}_pop{population}.json"
    common.write_json(out, records)
    print(f"[adapt_b {method} pop{population}] {len(records)} registros -> {out}")
    return records


def select_survivors(cfg: dict, records: list[dict]) -> list[dict]:
    """Marca supervivientes: top select_top_frac por AUC_B con restriccion de
    retencion A final. Opera dentro de (metodo, poblacion). Anota is_survivor.
    """
    ab = cfg["adapt_b"]
    drop_max = ab["retention_drop_max_pp"]
    frac = ab["select_top_frac"]

    by_group: dict[tuple, list[dict]] = {}
    for r in records:
        by_group.setdefault((r["method"], r["population"]), []).append(r)

    for r in records:
        r["eligible_retention"] = r["a_retention_drop_pp"] <= drop_max
        r["is_survivor"] = False

    for group in by_group.values():
        eligible = [r for r in group if r["eligible_retention"]]
        pool = eligible if eligible else group  # fallback: reportar si muy pocos
        k = max(1, int(round(frac * len(group))))
        ranked = sorted(pool, key=lambda r: r["auc_b"], reverse=True)
        for r in ranked[:k]:
            r["is_survivor"] = True
    return records


def label_general_models(cfg: dict, records: list[dict]) -> list[dict]:
    """Variante EWC: separa modelos GENERALES vs NO GENERALES.

    Con A ya acotado a una banda comparable (filtro de equidad), el discriminador
    es el desempeno en B. General = buenos generalistas A+B (top por B final);
    no general = buenos en A pero flojos en B (bottom por B final). Se opera dentro
    de cada (metodo, poblacion) para no mezclar efectos de generacion.
    Anota is_general / is_nongeneral.
    """
    ew = cfg["ewc"]
    top = ew["general_top_frac"]
    bot = ew["nongeneral_bottom_frac"]

    by_group: dict[tuple, list[dict]] = {}
    for r in records:
        r["is_general"] = False
        r["is_nongeneral"] = False
        by_group.setdefault((r["method"], r["population"]), []).append(r)

    for group in by_group.values():
        # generalidad = desempeno final en B (todos comparables en A por diseno).
        ranked = sorted(group, key=lambda r: r["b_final"], reverse=True)
        n = len(ranked)
        k_top = max(1, int(round(top * n)))
        k_bot = max(1, int(round(bot * n)))
        for r in ranked[:k_top]:
            r["is_general"] = True
        for r in ranked[-k_bot:]:
            # evitar solapamiento si el grupo es muy chico
            if not r["is_general"]:
                r["is_nongeneral"] = True
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["random_restarts", "snapshots", "repulsive"])
    ap.add_argument("--population", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = common.load_config(args.method)
    if args.device:
        cfg["runtime"]["device"] = args.device

    pops = [args.population] if args.population is not None else range(cfg["population"]["n_populations"])
    for p in pops:
        run_population(cfg, args.method, p)


if __name__ == "__main__":
    main()
