#!/usr/bin/env python3
"""Regenera la grafica de entrenamiento desde results_500.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "artifacts_500_contrast" / "results_500.json"
OUTPUT = ROOT / "artifacts_500_contrast" / "plots" / "training_metrics.png"

rows = json.loads(RESULTS.read_text(encoding="utf-8"))
epochs = [row["epoch"] for row in rows]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].plot(epochs, [row["loss"] for row in rows], marker="o")
axes[0].set_title("Perdida de entrenamiento")
axes[0].set_xlabel("Actualizacion")
axes[0].grid(alpha=0.3)

axes[1].plot(epochs, [row["accuracy"] for row in rows], marker="o", color="tab:green")
axes[1].set_title("Exactitud por pixel")
axes[1].set_xlabel("Actualizacion")
axes[1].set_ylim(0, 1)
axes[1].grid(alpha=0.3)

axes[2].plot(epochs, [row["iou"] for row in rows], marker="o", color="tab:blue")
axes[2].set_title("IoU de reconstruccion")
axes[2].set_xlabel("Actualizacion")
axes[2].set_ylim(0, 1)
axes[2].grid(alpha=0.3)

fig.tight_layout()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=180)
print(OUTPUT)
