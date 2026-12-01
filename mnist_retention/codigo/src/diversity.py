"""diversity.py - Repulsion funcional y metricas de diversidad (secciones 4 y 5).

Principios del protocolo:
  * Medir diversidad sobre PROBABILIDADES softmax a temperatura fija (o embeddings
    normalizados), NUNCA sobre logits crudos (premiaria solo cambios de escala).
  * Metricas funcionales sobre un conjunto fijo de referencia A (X_ref):
      - distancia de probabilidades (L2 media por pares),
      - tasa de desacuerdo de clase,
      - similitud de representaciones (CKA lineal).
  * El termino de repulsion para entrenamiento penaliza similitud entre miembros.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def softmax_T(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Softmax a temperatura fija."""
    return F.softmax(logits / temperature, dim=-1)


# ---------------------------------------------------------------------------
# Termino de repulsion (entrenamiento del metodo repulsive)
# ---------------------------------------------------------------------------
def repulsion_loss(
    probs: list[torch.Tensor],
    similarity: str = "cosine_softmax",
    pair_idx: list[tuple[int, int]] | None = None,
) -> torch.Tensor:
    """Similitud media por pares entre las probabilidades de los miembros.

    probs: lista de tensores [B,C] (softmax a temperatura) por miembro.
    pair_idx: subconjunto de pares (i,j) a usar; None = todos los pares i<j.
    Minimizar esta cantidad AUMENTA la diversidad.
    """
    n = len(probs)
    if pair_idx is None:
        pair_idx = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if not pair_idx:
        return probs[0].new_zeros(())
    sims = []
    for i, j in pair_idx:
        pi, pj = probs[i], probs[j]
        if similarity == "cosine_softmax":
            # coseno medio por muestra entre vectores de probabilidad.
            num = (pi * pj).sum(-1)
            den = pi.norm(dim=-1) * pj.norm(dim=-1) + 1e-12
            sims.append((num / den).mean())
        elif similarity == "l2_prob":
            # similitud = -distancia; minimizar sim = maximizar distancia.
            sims.append(-(pi - pj).pow(2).sum(-1).mean())
        else:
            raise ValueError(f"Similitud no soportada: {similarity}")
    return torch.stack(sims).mean()


# ---------------------------------------------------------------------------
# Metricas de diversidad funcional (analisis, post-entrenamiento)
# ---------------------------------------------------------------------------
@torch.no_grad()
def prob_distance_matrix(ref_logits: list[torch.Tensor], temperature: float) -> torch.Tensor:
    """Matriz NxN de distancia L2 media de probabilidades sobre X_ref."""
    probs = [softmax_T(l, temperature) for l in ref_logits]
    n = len(probs)
    d = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            dij = (probs[i] - probs[j]).pow(2).sum(-1).sqrt().mean().item()
            d[i, j] = d[j, i] = dij
    return d


@torch.no_grad()
def disagreement_matrix(ref_logits: list[torch.Tensor]) -> torch.Tensor:
    """Matriz NxN de tasa de desacuerdo de clase (argmax distinto) sobre X_ref."""
    preds = [l.argmax(-1) for l in ref_logits]
    n = len(preds)
    d = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            dij = (preds[i] != preds[j]).float().mean().item()
            d[i, j] = d[j, i] = dij
    return d


@torch.no_grad()
def linear_cka(a: torch.Tensor, b: torch.Tensor) -> float:
    """CKA lineal entre dos matrices de representaciones [N,da] y [N,db]."""
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    hsic = (a.t() @ b).pow(2).sum()
    na = (a.t() @ a).pow(2).sum().sqrt()
    nb = (b.t() @ b).pow(2).sum().sqrt()
    return (hsic / (na * nb + 1e-12)).item()


@torch.no_grad()
def cka_matrix(reps: list[torch.Tensor]) -> torch.Tensor:
    """Matriz NxN de CKA lineal entre representaciones de los miembros."""
    n = len(reps)
    d = torch.zeros(n, n)
    for i in range(n):
        d[i, i] = 1.0
        for j in range(i + 1, n):
            v = linear_cka(reps[i], reps[j])
            d[i, j] = d[j, i] = v
    return d


@torch.no_grad()
def diversity_summary(ref_logits: list[torch.Tensor], temperature: float) -> dict:
    """Resumen escalar de diversidad de una poblacion (medias fuera de diagonal)."""
    pd = prob_distance_matrix(ref_logits, temperature)
    dis = disagreement_matrix(ref_logits)
    n = len(ref_logits)
    off = ~torch.eye(n, dtype=torch.bool)
    return {
        "prob_distance_mean": pd[off].mean().item() if n > 1 else 0.0,
        "disagreement_mean": dis[off].mean().item() if n > 1 else 0.0,
    }
