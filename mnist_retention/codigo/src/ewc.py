"""ewc.py - Elastic Weight Consolidation (EWC) para la variante del protocolo.

Idea: al adaptar un checkpoint A hacia una nueva tarea, EWC agrega un termino que
penaliza alejarse de los pesos ancla (p.ej. los pesos de A), ponderado por la
informacion de Fisher F_i de cada parametro:

    L = CE_target(theta) + (lambda/2) * sum_i F_i * (theta_i - theta_ancla_i)^2

F_i (Fisher empirica) aproxima cuanto importa cada peso para la tarea ancla; asi
se protegen los pesos relevantes de A mientras se aprende C.

Uso en el experimento EWC:
  * ancla = pesos ORIGINALES de A.
  * Fisher calculada sobre train A (angulo 0).
  * Se compara la adaptacion a C (con EWC) de "modelos generales" (buenos en A y B)
    vs "no generales" (buenos en A pero flojos en B).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import data as data_mod
from models import build_model


@torch.no_grad()
def clone_anchor(state: dict) -> dict:
    """Copia desacoplada de los pesos ancla (en CPU)."""
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def compute_fisher(cfg: dict, state: dict, angle: int, device: torch.device,
                   n_samples: int, batch_size: int = 128, data_seed: int = 0) -> dict:
    """Fisher empirica diagonal sobre la tarea ancla (gradientes^2 promediados).

    Usa las etiquetas verdaderas de la tarea 'angle' (variante empirica estandar).
    Devuelve dict name->tensor (misma forma que los parametros) en CPU.
    """
    model = build_model(cfg).to(device)
    model.load_state_dict(state)
    model.eval()  # sin dropout; el MLP no tiene, pero es explicito

    loader = data_mod.get_dataloader(cfg, angle, "train", batch_size, data_seed)
    fisher = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters()}

    seen = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        for i in range(xb.shape[0]):
            model.zero_grad(set_to_none=True)
            logits = model(xb[i : i + 1])
            loss = F.cross_entropy(logits, yb[i : i + 1])
            loss.backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2
            seen += 1
            if seen >= n_samples:
                break
        if seen >= n_samples:
            break

    for n in fisher:
        fisher[n] = (fisher[n] / max(1, seen)).cpu()
    return fisher


def ewc_penalty(model: torch.nn.Module, fisher: dict, anchor: dict,
                device: torch.device) -> torch.Tensor:
    """Termino EWC = sum_i F_i * (theta_i - ancla_i)^2 (sin el factor lambda/2)."""
    loss = None
    for n, p in model.named_parameters():
        if n in fisher and n in anchor:
            f = fisher[n].to(device)
            a = anchor[n].to(device)
            term = (f * (p - a) ** 2).sum()
            loss = term if loss is None else loss + term
    if loss is None:
        return torch.zeros((), device=device)
    return loss
