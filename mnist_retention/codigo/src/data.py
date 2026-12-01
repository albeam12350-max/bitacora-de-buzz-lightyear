"""data.py - MNIST con divisiones fijas y transformaciones deterministas de tarea.

Diseno (seccion 2 del protocolo):
  * Division FIJA por id de imagen: MNIST train (60k) -> 50k train + 10k val
    con una permutacion sembrada; MNIST test oficial (10k) como test.
  * La transformacion de tarea se aplica DESPUES de dividir (evita fugas).
  * Tareas por transformacion:
      - Rotaciones (A=0, B=45, C=90): interpolacion bilineal, relleno fijo,
        0 grados = identidad exacta.
      - Espejo (tarea D): reflexion horizontal/vertical EXACTA (torch.flip),
        sin interpolacion ni relleno. Simetria discreta.
  * La MISMA transformacion para todas las poblaciones.
  * Pixeles en [0,1], fondo = fill (por defecto 0). No se normaliza por dataset
    para que el relleno de fondo coincida exactamente con el fondo real.
  * El orden de minibatches se fija con un generador sembrado (data_seed) para
    que sea identico entre candidatos.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from torchvision.transforms.functional import InterpolationMode, rotate

_INTERP = {
    "bilinear": InterpolationMode.BILINEAR,
    "nearest": InterpolationMode.NEAREST,
}


def _raw_mnist(root: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carga MNIST crudo en tensores float [N,1,28,28] en [0,1] y labels long.

    root == "__synthetic__" genera datos aleatorios reproducibles (solo para
    validacion local offline del pipeline, NO para experimentos reales).
    """
    if root == "__synthetic__":
        g = torch.Generator().manual_seed(0)
        x_tr = torch.rand(2000, 1, 28, 28, generator=g)
        y_tr = torch.randint(0, 10, (2000,), generator=g)
        x_te = torch.rand(500, 1, 28, 28, generator=g)
        y_te = torch.randint(0, 10, (500,), generator=g)
        return x_tr, y_tr.long(), x_te, y_te.long()
    Path(root).mkdir(parents=True, exist_ok=True)
    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)
    # data es uint8 [N,28,28]; a float [0,1] con canal.
    x_tr = tr.data.unsqueeze(1).float().div_(255.0)
    y_tr = tr.targets.long()
    x_te = te.data.unsqueeze(1).float().div_(255.0)
    y_te = te.targets.long()
    return x_tr, y_tr, x_te, y_te


@lru_cache(maxsize=None)
def _fixed_split(root: str, n_train: int, n_val: int, n_test: int, split_seed: int):
    """Division fija por id de imagen. Cacheada por configuracion.

    Devuelve (x_train,y_train, x_val,y_val, x_test,y_test) SIN rotar.
    """
    x_tr, y_tr, x_te, y_te = _raw_mnist(root)
    assert n_train + n_val <= x_tr.shape[0], "train+val excede MNIST train (60k)"
    assert n_test <= x_te.shape[0], "test excede MNIST test (10k)"
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(x_tr.shape[0], generator=g)
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    x_train, y_train = x_tr[train_idx], y_tr[train_idx]
    x_val, y_val = x_tr[val_idx], y_tr[val_idx]
    x_test, y_test = x_te[:n_test], y_te[:n_test]
    return x_train, y_train, x_val, y_val, x_test, y_test


# Alias aceptados para las simetrias de espejo (tarea D).
_MIRROR_H = {"mirror", "mirror_h", "flip_h", "hflip"}   # reflexion izquierda<->derecha
_MIRROR_V = {"mirror_v", "flip_v", "vflip"}             # reflexion arriba<->abajo


def is_mirror(spec) -> bool:
    """True si la especificacion de tarea es un espejo (y no una rotacion)."""
    s = str(spec).strip().lower()
    return s in _MIRROR_H or s in _MIRROR_V


def _apply_transform(x: torch.Tensor, spec, fill: float, interp: str) -> torch.Tensor:
    """Aplica la transformacion de una tarea a un lote [N,1,28,28].

    `spec` puede ser:
      * un angulo (int o str numerica) -> rotacion de ese angulo; 0 = identidad exacta.
      * "mirror"/"mirror_h"/"flip_h"/"hflip" -> espejo horizontal (reflexion L<->R).
      * "mirror_v"/"flip_v"/"vflip"          -> espejo vertical (reflexion arriba<->abajo).

    Los espejos son simetrias discretas EXACTAS (sin interpolacion ni relleno).
    """
    s = str(spec).strip().lower()
    if s in _MIRROR_H:
        return torch.flip(x, dims=[-1])   # invierte el eje de columnas (ancho)
    if s in _MIRROR_V:
        return torch.flip(x, dims=[-2])   # invierte el eje de filas (alto)
    # Rotacion.
    angle = int(float(s))
    if angle % 360 == 0:
        return x.clone()
    mode = _INTERP[interp]
    # rotate acepta el lote completo; expand=False mantiene 28x28.
    return rotate(x, angle=float(angle), interpolation=mode, expand=False, fill=[fill])


@lru_cache(maxsize=None)
def _transformed_split(root, n_train, n_val, n_test, split_seed, spec, fill, interp):
    """Division fija con la transformacion de tarea aplicada (cacheada). Aplanada a 784."""
    x_train, y_train, x_val, y_val, x_test, y_test = _fixed_split(
        root, n_train, n_val, n_test, split_seed
    )
    xr_train = _apply_transform(x_train, spec, fill, interp).reshape(x_train.shape[0], -1)
    xr_val = _apply_transform(x_val, spec, fill, interp).reshape(x_val.shape[0], -1)
    xr_test = _apply_transform(x_test, spec, fill, interp).reshape(x_test.shape[0], -1)
    return (xr_train, y_train, xr_val, y_val, xr_test, y_test)


def get_tensors(cfg: dict, task, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (X,y) aplanados para una tarea y division ('train'|'val'|'test').

    `task` es una especificacion de transformacion: un angulo (int) o un espejo
    (p.ej. "mirror_h"). Ver `_apply_transform`.
    """
    d = cfg["data"]
    xr = _transformed_split(
        d["root"], d["n_train"], d["n_val"], d["n_test"], d["split_seed"],
        task, d["fill"], d["interpolation"],
    )
    idx = {"train": (0, 1), "val": (2, 3), "test": (4, 5)}[split]
    return xr[idx[0]], xr[idx[1]]


def get_dataloader(
    cfg: dict,
    task,
    split: str,
    batch_size: int,
    data_seed: int | None,
    shuffle: bool = True,
) -> DataLoader:
    """DataLoader con orden de minibatches determinista (si data_seed no es None).

    `task` es una especificacion de transformacion: angulo (int) o espejo (str).
    """
    x, y = get_tensors(cfg, task, split)
    ds = TensorDataset(x, y)
    generator = None
    if shuffle and data_seed is not None:
        generator = torch.Generator().manual_seed(data_seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=cfg["runtime"].get("num_workers", 0),
        drop_last=False,
    )


def get_reference_set(cfg: dict, angle: int) -> torch.Tensor:
    """X_ref: subconjunto FIJO de train A (seccion 4/5). Sin labels, aplanado.

    Importante: se toma del angulo A (0) y NO usa rotaciones 45/90, para no
    anticipar B/C al medir diversidad.
    """
    x, _ = get_tensors(cfg, angle, "train")
    n_ref = cfg["diversity"]["n_ref"]
    g = torch.Generator().manual_seed(cfg["diversity"]["ref_seed"])
    idx = torch.randperm(x.shape[0], generator=g)[:n_ref]
    return x[idx].clone()
