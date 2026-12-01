"""Utilidades compartidas: carga de configs, semillas, dispositivo, checkpoints.

Mantiene la logica de infraestructura fuera de los modulos cientificos para que
data/models/train_a/... se concentren en el protocolo experimental.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Raiz del proyecto = carpeta que contiene configs/ y src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    """Fusiona 'override' sobre 'base' de forma recursiva (no muta los inputs)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(method: str | None = None, overrides: dict | None = None) -> dict:
    """Carga base.yaml y la fusiona con la config del metodo y overrides opcionales.

    method: 'random_restarts' | 'snapshots' | 'repulsive' | None (solo base).
    """
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    cfg = base
    if method is not None:
        method_path = CONFIG_DIR / f"{method}.yaml"
        if not method_path.exists():
            raise FileNotFoundError(f"Config de metodo no encontrada: {method_path}")
        cfg = _deep_merge(cfg, yaml.safe_load(method_path.read_text()))
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def resolve_device(pref: str = "auto") -> torch.device:
    """Resuelve el dispositivo respetando la preferencia de la config."""
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        return torch.device("cuda")
    if pref == "mps":
        return torch.device("mps")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed: int) -> None:
    """Fija todas las fuentes de aleatoriedad para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_seed(*parts: Any) -> int:
    """Deriva una semilla determinista a partir de componentes arbitrarios.

    Permite semillas estables por (metodo, poblacion, indice) sin colisiones.
    """
    h = hashlib.sha256("::".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def out_paths(cfg: dict) -> dict[str, Path]:
    """Devuelve las rutas de salida estandar creandolas si hace falta."""
    root = (PROJECT_ROOT / cfg["runtime"]["out_root"]).resolve()
    paths = {
        "checkpoints": root / "checkpoints",
        "results": root / "results",
        "figures": root / "figures",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


@dataclass
class CheckpointMeta:
    """Metadatos minimos que acompanan cada checkpoint A."""
    method: str
    population: int
    index: int
    init_seed: int
    data_seed: int
    trajectory_id: int  # -1 si no aplica (random restarts)
    acc_a_val: float
    acc_a_test: float
    loss_a_val: float
    epochs: int
    gen_cost_sec: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    meta: CheckpointMeta,
    history: dict,
    ref_logits: torch.Tensor | None,
) -> None:
    """Guarda pesos, estado del optimizador, historial, metadatos y logits ref."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "meta": meta.to_dict(),
        "history": history,
        "ref_logits": ref_logits.cpu() if ref_logits is not None else None,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict:
    """Carga un checkpoint A completo."""
    return torch.load(path, map_location=map_location, weights_only=False)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
