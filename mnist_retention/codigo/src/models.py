"""models.py - MLP ReLU del protocolo (seccion 3) y utilidades de evaluacion.

Arquitectura FIJA para todos los metodos:
  Flatten(28x28) -> Linear(784,256) -> ReLU -> Linear(256,256) -> ReLU -> Linear(256,10)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """MLP ReLU de 2 capas ocultas. La entrada ya llega aplanada a 784."""

    def __init__(self, in_dim: int = 784, hidden: tuple[int, int] = (256, 256), out_dim: int = 10):
        super().__init__()
        h1, h2 = hidden
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    @torch.no_grad()
    def hidden_activations(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Devuelve activaciones post-ReLU de cada capa oculta (para CKA/align)."""
        a1 = F.relu(self.fc1(x))
        a2 = F.relu(self.fc2(x))
        return [a1, a2]


def build_model(cfg: dict) -> MLP:
    m = cfg["model"]
    return MLP(in_dim=m["in_dim"], hidden=tuple(m["hidden"]), out_dim=m["out_dim"])


def build_optimizer(cfg_block: dict, model: nn.Module) -> torch.optim.Optimizer:
    """Crea el optimizador a partir de un bloque de config (train_a/adapt_b/eval_c)."""
    name = cfg_block["optimizer"].lower()
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=cfg_block["lr"],
            weight_decay=cfg_block.get("weight_decay", 0.0),
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg_block["lr"],
            momentum=cfg_block.get("momentum", 0.0),
            weight_decay=cfg_block.get("weight_decay", 0.0),
        )
    raise ValueError(f"Optimizador no soportado: {name}")


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device,
             batch_size: int = 1000) -> tuple[float, float]:
    """Devuelve (accuracy, loss) sobre (x,y) por lotes para no saturar memoria."""
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
        total += yb.shape[0]
    return correct / total, loss_sum / total


@torch.no_grad()
def reference_logits(model: nn.Module, x_ref: torch.Tensor, device: torch.device,
                     batch_size: int = 1000) -> torch.Tensor:
    """Logits de referencia sobre X_ref (para diversidad y verificacion)."""
    model.eval()
    outs = []
    for i in range(0, x_ref.shape[0], batch_size):
        outs.append(model(x_ref[i : i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)
