import argparse
from pathlib import Path

import imageio.v2 as imageio
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from model import CellNet, region_consensus_soft, REGION_SIZE, MEMORY_BITS


def parse_args():
    p = argparse.ArgumentParser(description="Build a matplotlib dashboard GIF from latest checkpoint")
    p.add_argument("--artifact-dir", type=str, default="artifacts_10k")
    p.add_argument("--out", type=str, default="artifacts_10k/gifs/dashboard_latest_ckpt.gif")
    p.add_argument("--steps-per-image", type=int, default=25)
    p.add_argument("--num-images", type=int, default=5)
    p.add_argument("--recall-steps", type=int, default=25)
    p.add_argument("--noise-std", type=float, default=0.5)
    p.add_argument("--mem-leak", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--save-image-index", type=int, default=2)
    p.add_argument("--ckpt", type=str, default=None, help="Specific checkpoint prefix, e.g. ckpt-350")
    return p.parse_args()


def build_model_variables(model):
    """Force-create all model variables with one tiny forward pass.

    tf.train.Checkpoint.restore() only fully loads variables that already
    exist. If restore() runs before the model is built, deferred restoration
    silently loads a partial/incorrect set, leaving the rest at random init
    (a degenerate model). Building first makes restore assign every weight.
    """
    dummy = tf.zeros((1, 5, 28, 28, 1), dtype=tf.float32)
    run_episode_for_dashboard(
        model,
        sequence=dummy,
        save_image_index=0,
        steps_per_image=1,
        recall_steps=1,
        noise_std=0.0,
    )


def load_latest_checkpoint_or_fallback(ckpt_dir, model):
    ckpt = tf.train.Checkpoint(model=model)
    latest = tf.train.latest_checkpoint(str(ckpt_dir))
    if latest is None:
        raise FileNotFoundError(f"No checkpoints found in: {ckpt_dir}")

    # Variables must exist before restore, or restoration is silently partial.
    build_model_variables(model)

    try:
        ckpt.restore(latest).assert_existing_objects_matched()
        return latest
    except Exception:
        state_file = ckpt_dir / "checkpoint"
        if not state_file.exists():
            raise
        lines = state_file.read_text(encoding="utf-8").splitlines()
        paths = []
        for line in lines:
            if line.startswith("all_model_checkpoint_paths:"):
                paths.append(line.split('"')[1])

        for rel in reversed(paths):
            candidate = str(ckpt_dir / rel)
            try:
                ckpt.restore(candidate).assert_existing_objects_matched()
                return candidate
            except Exception:
                continue
        raise RuntimeError("Could not restore any checkpoint from checkpoint state file")


def run_episode_for_dashboard(model, sequence, save_image_index, steps_per_image, recall_steps, noise_std, mem_leak=0.3):
    """Run one episode and collect recall traces for visualization."""
    b = tf.shape(sequence)[0]
    h = tf.shape(sequence)[2]
    w = tf.shape(sequence)[3]

    comm_state = tf.zeros((b, h, w, 8), dtype=tf.float32)
    reg_h = h // REGION_SIZE
    reg_w = w // REGION_SIZE
    regional_memory = tf.zeros((b, reg_h, reg_w, MEMORY_BITS), dtype=tf.float32)

    # Phase 1: present sequence and save one image.
    for img_i in range(sequence.shape[1]):
        pixel_img = sequence[:, img_i, ...]
        save_bit = 1.0 if img_i == save_image_index else 0.0

        for _ in range(steps_per_image):
            msg_delta, _pixel_out, mem_write = model(
                pixel_input=pixel_img,
                comm_state=comm_state,
                regional_memory=regional_memory,
                save_bit=save_bit,
                recall_bit=0.0,
                training=False,
            )
            comm_state = msg_delta
            if save_bit > 0.5:
                voted = region_consensus_soft(mem_write)
                regional_memory = (1.0 - mem_leak) * regional_memory + mem_leak * voted

    # Phase 2: reset/corrupt communication; keep memory.
    comm_state = tf.random.normal((b, h, w, 8), mean=0.0, stddev=noise_std)
    zero_pixels = tf.zeros((b, h, w, 1), dtype=tf.float32)

    # Phase 3: recall.
    traces = []
    for step in range(recall_steps):
        msg_delta, pixel_out, _mem_write = model(
            pixel_input=zero_pixels,
            comm_state=comm_state,
            regional_memory=regional_memory,
            save_bit=0.0,
            recall_bit=1.0,
            training=False,
        )
        comm_state = msg_delta

        traces.append(
            {
                "step": step + 1,
                "recon": pixel_out[0, ..., 0].numpy(),
                "comm_mean": float(tf.reduce_mean(comm_state).numpy()),
                "comm_std": float(tf.math.reduce_std(comm_state).numpy()),
                "memory": regional_memory[0].numpy(),
            }
        )

    target = sequence[0, save_image_index, ..., 0].numpy()
    return target, traces


def frame_to_array(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf.reshape(h, w, 4)[..., :3]


def load_training_logs(artifact_dir):
    """Load the exp2 training history (list of per-epoch metric dicts) from the
    results JSON produced by run.py. Returns [] if none is found."""
    for candidate in sorted(Path(artifact_dir).glob("results*.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list) and data and isinstance(data[0], dict) and "epoch" in data[0]:
            return data
    return []


def draw_exp2_plot(ax, logs):
    """Draw an exp2-style training-curve panel: accuracy and IoU on the left
    axis (both in [0, 1]) and loss on a twin right axis."""
    if not logs:
        ax.axis("off")
        ax.text(0.5, 0.5, "no training logs", ha="center", va="center", fontsize=9)
        return

    epochs = [x["epoch"] for x in logs]
    losses = [x.get("loss", 0.0) for x in logs]
    accs = [x.get("accuracy", 0.0) for x in logs]
    ious = [x.get("iou", 0.0) for x in logs]

    ax.plot(epochs, accs, color="tab:green", linewidth=1.5, label="accuracy")
    ax.plot(epochs, ious, color="tab:blue", linewidth=1.5, label="IoU")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("acc / IoU")
    ax.set_title("Training curves (exp2)")

    ax_loss = ax.twinx()
    ax_loss.plot(epochs, losses, color="tab:red", linewidth=1.5, label="loss")
    ax_loss.set_ylabel("loss", color="tab:red")
    ax_loss.tick_params(axis="y", labelcolor="tab:red")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_loss.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7)


def build_dashboard_frames(target, traces, ckpt_name, logs=None):
    frames = []
    for tr in traces:
        recon = np.clip(tr["recon"], 0.0, 1.0)
        recon_bin = (recon >= 0.5).astype(np.float32)
        diff = np.abs(target - recon)

        fig = plt.figure(figsize=(12, 6))
        ax1 = fig.add_subplot(2, 3, 1)
        ax2 = fig.add_subplot(2, 3, 2)
        ax3 = fig.add_subplot(2, 3, 3)
        ax4 = fig.add_subplot(2, 3, 4)
        ax5 = fig.add_subplot(2, 3, 5)

        ax1.imshow(target, cmap="gray", vmin=0.0, vmax=1.0)
        ax1.set_title("Target (saved image)")
        ax1.axis("off")

        # Auto-contrast the continuous recall: the raw output is often compressed
        # around 0.5, so a fixed [0,1] scale renders it as a flat gray blob. Use
        # robust percentiles to reveal whatever structure is actually present.
        lo, hi = np.percentile(recon, [2.0, 98.0])
        if hi - lo < 1e-3:
            lo, hi = float(recon.min()), float(recon.max())
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        ax2.imshow(recon, cmap="gray", vmin=lo, vmax=hi)
        ax2.set_title(f"Recall step {tr['step']} [{lo:.2f}, {hi:.2f}]")
        ax2.axis("off")

        # Scale abs-error to its actual max so mid-range values are not all pink.
        err_max = max(float(diff.max()), 1e-3)
        ax3.imshow(diff, cmap="magma", vmin=0.0, vmax=err_max)
        ax3.set_title(f"Abs error (max={err_max:.2f})")
        ax3.axis("off")

        ax5.imshow(recon_bin, cmap="gray", vmin=0.0, vmax=1.0)
        ax5.set_title("Recall (binarized @0.5)")
        ax5.axis("off")

        mem = tr["memory"]  # (reg_h, reg_w, MEMORY_BITS)
        reg_h, reg_w, n_bits = mem.shape
        mem_flat = mem.reshape(reg_h * reg_w, n_bits)  # (49, 10)
        ax4.imshow(mem_flat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax4.set_title(f"Regional memory ({reg_h}x{reg_w} regions x {n_bits} bits)")
        ax4.set_xlabel("bit index")
        ax4.set_ylabel("region index")

        # Final panel: exp2-style training curves (loss / accuracy / IoU).
        ax6 = fig.add_subplot(2, 3, 6)
        draw_exp2_plot(ax6, logs)

        fig.suptitle(
            f"Exp2 Dashboard | checkpoint={ckpt_name} | step={tr['step']} | "
            f"comm_mean={tr['comm_mean']:.3f} | comm_std={tr['comm_std']:.3f}",
            fontsize=10,
        )
        fig.tight_layout(rect=[0, 0.02, 1, 0.95])

        frames.append(frame_to_array(fig))
        plt.close(fig)

    return frames


def main():
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    artifact_dir = Path(args.artifact_dir)
    ckpt_dir = artifact_dir / "checkpoints"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = CellNet(hidden=128)
    if args.ckpt:
        ckpt = tf.train.Checkpoint(model=model)
        # Build variables before restore to avoid partial deferred restoration.
        build_model_variables(model)
        ckpt.restore(str(ckpt_dir / args.ckpt)).assert_existing_objects_matched()
        restored = str(ckpt_dir / args.ckpt)
    else:
        restored = load_latest_checkpoint_or_fallback(ckpt_dir, model)
    ckpt_name = Path(restored).name

    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)
    x_train = (x_train >= 0.5).astype(np.float32)
    x_train = np.expand_dims(x_train, -1)

    # Build one deterministic sequence of 5 images (batch=1).
    idx = np.random.choice(len(x_train), size=args.num_images, replace=False)
    seq = x_train[idx][np.newaxis, ...]
    seq = tf.convert_to_tensor(seq, dtype=tf.float32)

    save_idx = max(0, min(args.num_images - 1, args.save_image_index))
    target, traces = run_episode_for_dashboard(
        model,
        sequence=seq,
        save_image_index=save_idx,
        steps_per_image=args.steps_per_image,
        recall_steps=args.recall_steps,
        noise_std=args.noise_std,
        mem_leak=args.mem_leak,
    )

    frames = build_dashboard_frames(target, traces, ckpt_name=ckpt_name, logs=load_training_logs(artifact_dir))
    if not frames:
        raise RuntimeError("No frames generated for dashboard GIF")

    imageio.mimsave(out_path, frames, duration=0.35)
    print(f"restored_checkpoint={restored}")
    print(f"saved_dashboard_gif={out_path.resolve()}")
    print(f"num_frames={len(frames)}")


if __name__ == "__main__":
    main()
