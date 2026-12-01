"""Interactive web UI backend for the experiment_002 memory NCA.

Stateful engine that mirrors run_episode() step by step so the browser can:
  - present N hand-drawn images (one flagged as SAVE) into regional memory,
  - disrupt the communication channel with gaussian noise,
  - recall from memory, and
  - scrub the whole evolution frame by frame.

Every model step is recorded as a frame (pixel belief, memory heatmap, and
communication energy) so the frontend slider can replay the system dynamics.
"""
import os
import sys
import threading
from pathlib import Path

# Keep TF quiet and single-threaded (fast for tiny per-step inference).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory

# run.py / model.py live one directory up.
EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from model import CellNet, region_consensus_soft, REGION_SIZE, MEMORY_BITS  # noqa: E402

GRID = 28
REG = GRID // REGION_SIZE  # 7
DEFAULT_CKPT_DIR = EXP_DIR / "artifacts_500_contrast" / "checkpoints"


def _to_u8(arr):
    """Clip a float array to [0,1] and return a flat list of uint8 (0..255)."""
    a = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    return (a * 255.0 + 0.5).astype(np.uint8).flatten().tolist()


class MemoryCAEngine:
    """Single-session stateful runner for the trained recall NCA."""

    def __init__(self, ckpt_dir: Path):
        self.lock = threading.Lock()
        self.model = CellNet(hidden=128)
        self._build_variables()
        self.ckpt_name = self._restore(ckpt_dir)
        self.reset()

    def _build_variables(self):
        """Create all variables before restore (avoids partial deferred load)."""
        self.model(
            pixel_input=tf.zeros((1, GRID, GRID, 1)),
            comm_state=tf.zeros((1, GRID, GRID, 8)),
            regional_memory=tf.zeros((1, REG, REG, MEMORY_BITS)),
            save_bit=0.0,
            recall_bit=0.0,
            training=False,
        )

    def _restore(self, ckpt_dir: Path):
        latest = tf.train.latest_checkpoint(str(ckpt_dir))
        if latest is None:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        ckpt = tf.train.Checkpoint(model=self.model)
        status = ckpt.restore(latest)
        status.assert_existing_objects_matched()
        status.expect_partial()  # El checkpoint tambien contiene el optimizador de entrenamiento.
        return Path(latest).name

    # ---- state -----------------------------------------------------------
    def reset(self):
        self.comm = tf.zeros((1, GRID, GRID, 8), dtype=tf.float32)
        self.memory = tf.zeros((1, REG, REG, MEMORY_BITS), dtype=tf.float32)
        self.history = []
        self.step = 0
        self._record(phase="reset", label="Estado inicial (memoria y comms en cero)",
                     pixel=np.zeros((GRID, GRID)))
        return self.state()

    def _comm_energy(self):
        # Mean abs over the 8 message channels -> per-cell activity in [0, ~].
        e = tf.reduce_mean(tf.abs(self.comm), axis=-1)[0].numpy()
        return e

    def _memory_map(self):
        # Mean over the 16 memory bits per region -> 7x7 heatmap in [0,1].
        return tf.reduce_mean(self.memory, axis=-1)[0].numpy()

    def _record(self, phase, label, pixel):
        self.history.append({
            "index": len(self.history),
            "step": self.step,
            "phase": phase,
            "label": label,
            "pixel": _to_u8(pixel),
            "comm": _to_u8(self._comm_energy()),
            "memory": _to_u8(self._memory_map()),
        })

    def state(self):
        return {
            "checkpoint": self.ckpt_name,
            "total_frames": len(self.history),
            "history": self.history,
        }

    # ---- actions ---------------------------------------------------------
    def present(self, images, save_index, steps, mem_leak):
        """Present each image for `steps` steps; write the SAVE one to memory."""
        with self.lock:
            for img_i, img in enumerate(images):
                pixel_img = self._prep_image(img)
                save = 1.0 if img_i == save_index else 0.0
                for s in range(steps):
                    msg, pix, mem_write = self.model(
                        pixel_input=pixel_img,
                        comm_state=self.comm,
                        regional_memory=self.memory,
                        save_bit=save,
                        recall_bit=0.0,
                        training=False,
                    )
                    self.comm = msg
                    if save > 0.0:
                        voted = region_consensus_soft(mem_write)
                        self.memory = (1.0 - mem_leak) * self.memory + mem_leak * voted
                    self.step += 1
                    tag = "GUARDANDO" if save > 0.0 else "mostrando"
                    self._record(
                        phase="present",
                        label=f"Presentacion img #{img_i + 1} ({tag}) — paso {s + 1}/{steps}",
                        pixel=pix[0, ..., 0].numpy(),
                    )
            return self.state()

    def disrupt(self, noise_std):
        """Corrupt the communication channel; memory is preserved."""
        with self.lock:
            self.comm = tf.random.normal((1, GRID, GRID, 8), mean=0.0, stddev=noise_std)
            self.step += 1
            self._record(
                phase="disrupt",
                label=f"Comunicaciones disrumpidas (ruido std={noise_std:.2f})",
                pixel=np.zeros((GRID, GRID)),
            )
            return self.state()

    def recall(self, steps):
        """Reconstruct the saved image from memory over `steps` steps."""
        with self.lock:
            zero_pixels = tf.zeros((1, GRID, GRID, 1), dtype=tf.float32)
            for s in range(steps):
                msg, pix, _ = self.model(
                    pixel_input=zero_pixels,
                    comm_state=self.comm,
                    regional_memory=self.memory,
                    save_bit=0.0,
                    recall_bit=1.0,
                    training=False,
                )
                self.comm = msg
                self.step += 1
                self._record(
                    phase="recall",
                    label=f"Recall desde memoria — paso {s + 1}/{steps}",
                    pixel=pix[0, ..., 0].numpy(),
                )
            return self.state()

    @staticmethod
    def _prep_image(img_784):
        """Binarize a drawn image (list of 784 floats in [0,1]) to (1,28,28,1)."""
        a = np.asarray(img_784, dtype=np.float32).reshape(GRID, GRID)
        a = (a >= 0.5).astype(np.float32)
        return tf.convert_to_tensor(a.reshape(1, GRID, GRID, 1), dtype=tf.float32)


app = Flask(__name__, static_folder=str(Path(__file__).resolve().parent / "static"))
engine = MemoryCAEngine(DEFAULT_CKPT_DIR)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/state")
def api_state():
    return jsonify(engine.state())


@app.route("/api/reset", methods=["POST"])
def api_reset():
    return jsonify(engine.reset())


@app.route("/api/present", methods=["POST"])
def api_present():
    data = request.get_json(force=True)
    images = data["images"]
    save_index = int(data.get("save_index", 0))
    steps = int(data.get("steps", 12))
    mem_leak = float(data.get("mem_leak", 0.3))
    return jsonify(engine.present(images, save_index, steps, mem_leak))


@app.route("/api/disrupt", methods=["POST"])
def api_disrupt():
    data = request.get_json(force=True)
    noise_std = float(data.get("noise_std", 0.5))
    return jsonify(engine.disrupt(noise_std))


@app.route("/api/recall", methods=["POST"])
def api_recall():
    data = request.get_json(force=True)
    steps = int(data.get("steps", 30))
    return jsonify(engine.recall(steps))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"Serving on http://127.0.0.1:{port}  (checkpoint={engine.ckpt_name})")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
