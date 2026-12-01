"""eval_c.py - Evaluacion ciega en C (90 grados), seccion 7.

Evaluacion PRINCIPAL (propiedad del minimo A): se recuperan los pesos ORIGINALES
de A (no los posteriores a B), se reinicia el optimizador y se adapta a C con igual
presupuesto, semillas y orden de datos. Se miden accuracy C en pasos, AUC, pasos
para alcanzar un umbral predefinido, accuracy final C y retencion A.

Evaluacion SECUNDARIA (aprendizaje secuencial A->B->C): desde pesos A se adapta a B
y luego se continua en C, midiendo C, retencion A y B. Responde una pregunta
distinta (efecto de trayectoria) y NO debe mezclarse con la principal.

Este modulo solo COMPUTA curvas en C para TODOS los checkpoints; la asignacion de
supervivientes/controles y las comparaciones H1/H2 viven en stats.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

import common
import data as data_mod
from adapt_b import adapt_from_weights, _steps_to_threshold


def run_population(cfg: dict, method: str, population: int, mode: str = "principal") -> list[dict]:
    device = common.resolve_device(cfg["runtime"]["device"])
    paths = common.out_paths(cfg)
    ec = cfg["eval_c"]
    ab = cfg["adapt_b"]
    angle_a, angle_b, angle_c = cfg["data"]["angle_a"], cfg["data"]["angle_b"], cfg["data"]["angle_c"]
    angle_d = cfg["data"].get("angle_d", "mirror_h")
    thr = ec["acc_threshold"]

    ckpt_dir = paths["checkpoints"] / method / f"pop{population}"
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No hay checkpoints en {ckpt_dir}; corre train_a primero.")

    records = []
    for path in ckpts:
        ck = common.load_checkpoint(path)
        state_a = ck["model_state"]

        if mode == "principal":
            # Adaptacion a C DESDE los pesos originales de A.
            res = adapt_from_weights(cfg, device, state_a, angle_c, ec, ec["probe_steps"], {"a": angle_a})
            steps = res["probe_steps"]
            rec = {
                "method": method, "population": population, "index": ck["meta"]["index"],
                "trajectory_id": ck["meta"]["trajectory_id"], "acc_a_val": ck["meta"]["acc_a_val"],
                "ckpt": str(path.relative_to(paths["checkpoints"])),
                "auc_c": res["auc_target"], "c_final": res["target_final"],
                "a_retention_final": res["ret_a_final"],
                "steps_to_thr": _steps_to_threshold(steps, res["target_acc"], thr),
                "c_curve": res["target_acc"], "a_retention_curve": res["ret_a_acc"],
                "probe_steps": steps,
            }
        elif mode == "d_mirror":
            # Tarea D (espejo): adaptar a D DESDE los pesos originales de A, igual
            # mecanica que 'principal' pero hacia la simetria de espejo.
            res = adapt_from_weights(cfg, device, state_a, angle_d, ec, ec["probe_steps"], {"a": angle_a})
            steps = res["probe_steps"]
            rec = {
                "method": method, "population": population, "index": ck["meta"]["index"],
                "trajectory_id": ck["meta"]["trajectory_id"], "acc_a_val": ck["meta"]["acc_a_val"],
                "ckpt": str(path.relative_to(paths["checkpoints"])),
                "auc_d": res["auc_target"], "d_final": res["target_final"],
                "a_retention_final_d": res["ret_a_final"],
                "steps_to_thr_d": _steps_to_threshold(steps, res["target_acc"], thr),
                "d_curve": res["target_acc"], "a_retention_curve_d": res["ret_a_acc"],
                "probe_steps": steps,
            }
        elif mode == "sequential":
            # Secundaria: A->B (presupuesto B) y luego continuar en C.
            resb = adapt_from_weights(cfg, device, state_a, angle_b, ab, ab["probe_steps"], {"a": angle_a})
            # Estado posterior a B: re-adaptar reconstruyendo (adapt_from_weights no
            # retorna pesos, asi que repetimos B y seguimos en C en un paso continuo).
            res = _adapt_sequential(cfg, device, state_a, angle_b, angle_c, ab, ec,
                                    {"a": angle_a, "b": angle_b})
            steps = res["probe_steps"]
            rec = {
                "method": method, "population": population, "index": ck["meta"]["index"],
                "trajectory_id": ck["meta"]["trajectory_id"], "acc_a_val": ck["meta"]["acc_a_val"],
                "ckpt": str(path.relative_to(paths["checkpoints"])),
                "auc_c_seq": res["auc_target"], "c_final_seq": res["target_final"],
                "a_retention_final": res["ret_a_final"], "b_retention_final": res["ret_b_final"],
                "steps_to_thr_seq": _steps_to_threshold(steps, res["target_acc"], thr),
                "c_curve_seq": res["target_acc"], "probe_steps": steps,
            }
        elif mode == "ewc":
            # Variante EWC: Fisher sobre A, adaptar a C DESDE pesos A protegiendo A.
            import ewc as ewc_mod
            ew = cfg["ewc"]
            fisher = ewc_mod.compute_fisher(
                cfg, state_a, angle_a, device, ew["fisher_samples"],
                batch_size=ec["batch_size"], data_seed=cfg["train_a"]["data_seed"],
            )
            ewc_cfg = {"fisher": fisher, "anchor": ewc_mod.clone_anchor(state_a), "lambda": ew["lambda"]}
            res = adapt_from_weights(cfg, device, state_a, angle_c, ec, ec["probe_steps"],
                                     {"a": angle_a}, ewc=ewc_cfg)
            steps = res["probe_steps"]
            rec = {
                "method": method, "population": population, "index": ck["meta"]["index"],
                "trajectory_id": ck["meta"]["trajectory_id"], "acc_a_val": ck["meta"]["acc_a_val"],
                "ckpt": str(path.relative_to(paths["checkpoints"])),
                "auc_c_ewc": res["auc_target"], "c_final_ewc": res["target_final"],
                "a_retention_final_ewc": res["ret_a_final"],
                "steps_to_thr_ewc": _steps_to_threshold(steps, res["target_acc"], thr),
                "c_curve_ewc": res["target_acc"], "a_retention_curve_ewc": res["ret_a_acc"],
                "probe_steps": steps,
            }
        else:
            raise ValueError(f"modo desconocido: {mode}")

        records.append(rec)
        key = {"principal": "auc_c", "sequential": "auc_c_seq", "ewc": "auc_c_ewc",
               "d_mirror": "auc_d"}[mode]
        print(f"[eval_c:{mode} {method} pop{population}] idx{rec['index']} {key}={rec[key]:.4f}")

    suffix = {"principal": "c_blind_raw", "sequential": "c_sequential_raw", "ewc": "c_ewc_raw",
              "d_mirror": "d_mirror_raw"}[mode]
    out = paths["results"] / suffix / f"{method}_pop{population}.json"
    common.write_json(out, records)
    print(f"[eval_c:{mode} {method} pop{population}] {len(records)} registros -> {out}")
    return records


def _adapt_sequential(cfg, device, state_a, angle_b, angle_c, block_b, block_c, retention_angles):
    """A->B->C continuo: adapta B (budget B) y luego C (budget C) con un solo
    modelo, midiendo C como objetivo y retenciones A/B en los pasos de C."""
    import itertools
    import torch.nn.functional as F
    from models import build_model, build_optimizer, evaluate

    model = build_model(cfg).to(device)
    model.load_state_dict(state_a)

    # Fase B: optimizador reiniciado, presupuesto B completo (sin sondeo).
    opt_b = build_optimizer(block_b, model)
    loader_b = data_mod.get_dataloader(cfg, angle_b, "train", block_b["batch_size"], block_b["data_seed"])
    stream_b = itertools.cycle(loader_b)
    for _ in range(max(block_b["probe_steps"])):
        xb, yb = next(stream_b)
        xb, yb = xb.to(device), yb.to(device)
        model.train(); opt_b.zero_grad()
        F.cross_entropy(model(xb), yb).backward(); opt_b.step()

    # Fase C: optimizador reiniciado, sondeo en los pasos de C.
    opt_c = build_optimizer(block_c, model)
    loader_c = data_mod.get_dataloader(cfg, angle_c, "train", block_c["batch_size"], block_c["data_seed"])
    xt_val, yt_val = data_mod.get_tensors(cfg, angle_c, "val")
    ret_data = {name: data_mod.get_tensors(cfg, ang, "val") for name, ang in retention_angles.items()}
    stream_c = itertools.cycle(loader_c)

    from adapt_b import _auc_over_steps
    probe_steps = block_c["probe_steps"]
    curve_t, curve_ret = [], {name: [] for name in retention_angles}

    def probe():
        curve_t.append(evaluate(model, xt_val, yt_val, device)[0])
        for name, (xv, yv) in ret_data.items():
            curve_ret[name].append(evaluate(model, xv, yv, device)[0])

    step = 0
    pset = set(probe_steps)
    if 0 in pset:
        probe()
    while step < max(probe_steps):
        xb, yb = next(stream_c)
        xb, yb = xb.to(device), yb.to(device)
        model.train(); opt_c.zero_grad()
        F.cross_entropy(model(xb), yb).backward(); opt_c.step()
        step += 1
        if step in pset:
            probe()

    out = {
        "probe_steps": probe_steps, "target_acc": curve_t,
        "auc_target": _auc_over_steps(probe_steps, curve_t), "target_final": curve_t[-1],
    }
    for name in retention_angles:
        out[f"ret_{name}_final"] = curve_ret[name][-1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["random_restarts", "snapshots", "repulsive"])
    ap.add_argument("--population", type=int, default=None)
    ap.add_argument("--mode", default="principal",
                    choices=["principal", "sequential", "ewc", "d_mirror"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = common.load_config(args.method)
    if args.device:
        cfg["runtime"]["device"] = args.device

    pops = [args.population] if args.population is not None else range(cfg["population"]["n_populations"])
    for p in pops:
        run_population(cfg, args.method, p, args.mode)


if __name__ == "__main__":
    main()
