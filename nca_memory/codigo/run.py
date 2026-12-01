import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from model import (
    CellNet,
    region_consensus_soft,
    REGION_SIZE,
    MEMORY_BITS,
)


def parse_args():
    p = argparse.ArgumentParser(description="NCA recall with shared regional memory")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps-per-image", type=int, default=25)
    p.add_argument("--num-images", type=int, default=5)
    p.add_argument("--recall-steps", type=int, default=25)
    p.add_argument("--noise-std", type=float, default=0.5)
    p.add_argument(
        "--mem-leak",
        type=float,
        default=0.3,
        help="Leak rate for soft memory integration (0<a<=1). Memory converges "
        "slowly toward the region's soft consensus: mem = (1-a)*mem + a*vote.",
    )
    p.add_argument(
        "--contrast-weight",
        type=float,
        default=1.0,
        help="Weight of the anti-collapse contrastive loss (0 disables it).",
    )
    p.add_argument(
        "--contrast-temp",
        type=float,
        default=0.5,
        help="Temperature for the contrastive loss softmax.",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--artifact-dir", type=str, default="artifacts")
    p.add_argument("--output", type=str, default="artifacts/results_exp2.json")
    return p.parse_args()


def sample_sequences(images, batch_size, num_images, rng):
    n = images.shape[0]
    idx = rng.integers(0, n, size=(batch_size, num_images))
    seq = images[idx]  # (B, N, 28, 28, 1)
    save_idx = rng.integers(0, num_images, size=(batch_size,))
    return seq, save_idx


def run_episode(model, seq, save_idx, steps_per_image, recall_steps, noise_std,
                training=False, mem_leak=0.3):
    """Run one full pipeline episode.

    1) Show 5 images, 25 steps each. One image has SAVE=1.
    2) Reset/corrupt communication with noise; keep regional memory.
    3) Recall from memory and reconstruct saved image.

    Memory is written by *leaky soft integration*: each save step nudges the
    region memory toward the soft consensus vote by a fraction ``mem_leak``
    instead of overwriting it. This keeps memory continuous (no STE), lets the
    write network receive clean gradients, and gives the recall network a
    smooth, high-information signal to read.
    """
    b = tf.shape(seq)[0]
    h = tf.shape(seq)[2]
    w = tf.shape(seq)[3]

    comm_state = tf.zeros((b, h, w, 8), dtype=tf.float32)
    # Regional memory: one shared 16-value vector per 4x4 region.
    reg_h = h // REGION_SIZE
    reg_w = w // REGION_SIZE
    regional_memory = tf.zeros((b, reg_h, reg_w, MEMORY_BITS), dtype=tf.float32)

    save_idx_t = tf.convert_to_tensor(save_idx, dtype=tf.int32)
    num_images = seq.shape[1]

    for img_i in range(num_images):
        pixel_img = seq[:, img_i, ...]
        save_mask = tf.cast(tf.equal(save_idx_t, img_i), tf.float32)

        for _ in range(steps_per_image):
            msg_delta, _pixel_out, mem_write = model(
                pixel_input=pixel_img,
                comm_state=comm_state,
                regional_memory=regional_memory,
                save_bit=save_mask,
                recall_bit=0.0,
                training=training,
            )
            # Presentation: replace state each step (avoids accumulation over
            # the long 5x10-step presentation that would saturate comm_state).
            comm_state = msg_delta
            # Leaky-soft memory write: converge slowly toward the soft consensus
            # only for samples where SAVE is active for this image.
            voted = region_consensus_soft(mem_write)
            leaked = (1.0 - mem_leak) * regional_memory + mem_leak * voted
            save_mask_4d = tf.reshape(save_mask, (-1, 1, 1, 1))
            regional_memory = save_mask_4d * leaked + (1.0 - save_mask_4d) * regional_memory

    # Corrupt/reset communications; keep memory.
    comm_state = tf.random.normal((b, h, w, 8), mean=0.0, stddev=noise_std)
    zero_pixels = tf.zeros((b, h, w, 1), dtype=tf.float32)

    recall_frames = []
    pixel_out = zero_pixels
    for _ in range(recall_steps):
        msg_delta, pixel_out, mem_write = model(
            pixel_input=zero_pixels,
            comm_state=comm_state,
            regional_memory=regional_memory,
            save_bit=0.0,
            recall_bit=1.0,
            training=training,
        )
        comm_state = msg_delta
        recall_frames.append(pixel_out)

    # Gather target image that had SAVE active for each sample.
    targets = []
    for i in range(seq.shape[0]):
        targets.append(seq[i, save_idx[i], ...])
    target = tf.stack(targets, axis=0)

    return pixel_out, target, regional_memory, recall_frames


def bce_loss(y_true, y_pred, pos_weight=2.0):
    """Weighted BCE loss to counter class imbalance (many background pixels)."""
    eps = 1e-6
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    weighted = y_true * pos_weight * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    return -tf.reduce_mean(weighted)


def dice_loss(y_true, y_pred):
    """Soft-IoU / Dice loss. Optimizes overlap directly (unlike BCE, which is
    dominated by the many easy background pixels)."""
    eps = 1e-6
    inter = tf.reduce_sum(y_pred * y_true, axis=[1, 2, 3])
    denom = tf.reduce_sum(y_pred + y_true, axis=[1, 2, 3])
    dice = (2.0 * inter + eps) / (denom + eps)
    return tf.reduce_mean(1.0 - dice)


def contrastive_recall_loss(y_true, y_pred, temperature=0.5):
    """Anti-collapse loss: each reconstruction must match ITS OWN target more
    than any other target in the batch.

    Builds the pairwise BCE matrix bce[i, j] = BCE(recon_i, target_j), turns it
    into a similarity (negative BCE), and applies a row-wise softmax
    cross-entropy whose correct label is the diagonal (i -> i). A collapsed
    model that outputs the same blob for every sample gets identical similarity
    to every target, so the softmax is uniform and this loss is maximal. This
    directly rewards per-sample specificity, which BCE/Dice do not.

    Needs batch_size > 1 (returns 0 otherwise).
    """
    b = tf.shape(y_pred)[0]
    n = tf.cast(tf.reduce_prod(tf.shape(y_pred)[1:]), tf.float32)
    eps = 1e-6
    r = tf.reshape(tf.clip_by_value(y_pred, eps, 1.0 - eps), (b, -1))  # (B, N)
    t = tf.reshape(y_true, (b, -1))  # (B, N)
    log_r = tf.math.log(r)          # (B, N)
    log_1mr = tf.math.log(1.0 - r)  # (B, N)
    # bce[i, j] = -(1/N) * ( log_r[i] . t[j] + log_1mr[i] . (1 - t[j]) )
    bce = -(tf.matmul(log_r, t, transpose_b=True)
            + tf.matmul(log_1mr, 1.0 - t, transpose_b=True)) / n  # (B, B)
    sim = -bce / temperature  # higher = more similar
    labels = tf.range(b)
    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=sim)
    # Guard against batch size 1 (no negatives -> undefined contrast).
    return tf.cond(b > 1, lambda: tf.reduce_mean(ce), lambda: tf.constant(0.0))


def pixel_accuracy(y_true, y_pred):
    pred = tf.cast(y_pred >= 0.5, tf.float32)
    return tf.reduce_mean(tf.cast(tf.equal(pred, y_true), tf.float32))


def iou_score(y_true, y_pred):
    """Intersection-over-Union metric."""
    pred = tf.cast(y_pred >= 0.5, tf.float32)
    intersection = tf.reduce_sum(pred * y_true, axis=[1, 2])
    union = tf.reduce_sum(pred + y_true - pred * y_true, axis=[1, 2])
    iou = intersection / (union + 1e-6)
    return tf.reduce_mean(iou)


def memory_entropy_penalty(memory):
    """Regularization to encourage memory diversity (avoid collapse to constant)."""
    eps = 1e-6
    p = tf.clip_by_value(memory, eps, 1.0 - eps)
    entropy = -(p * tf.math.log(p) + (1.0 - p) * tf.math.log(1.0 - p))
    return tf.reduce_mean(entropy)


def save_plot(logs, path):
    if not logs:
        return
    epochs = [x["epoch"] for x in logs]
    losses = [x["loss"] for x in logs]
    accs = [x["accuracy"] for x in logs]
    mem_ones = [x["memory_ones_ratio"] for x in logs]

    img = Image.new("RGB", (1400, 420), "white")
    draw = ImageDraw.Draw(img)
    panel_w = 1400 // 3
    margin = 28

    def draw_series(k, title, vals):
        x0 = k * panel_w + margin
        y0 = margin
        x1 = (k + 1) * panel_w - margin
        y1 = 420 - margin
        draw.rectangle([x0, y0, x1, y1], outline="black", width=1)
        draw.text((x0 + 8, y0 + 6), title, fill="black")
        if len(vals) < 2:
            return
        vmin, vmax = min(vals), max(vals)
        if abs(vmax - vmin) < 1e-8:
            vmax = vmin + 1e-8
        pts = []
        for i, v in enumerate(vals):
            px = x0 + int((i / (len(vals) - 1)) * (x1 - x0))
            py = y1 - int(((v - vmin) / (vmax - vmin)) * (y1 - y0 - 20)) - 10
            pts.append((px, py))
        draw.line(pts, fill="blue", width=2)

    draw_series(0, "Loss (BCE)", losses)
    draw_series(1, "Pixel Accuracy", accs)
    draw_series(2, "Memory Ones Ratio", mem_ones)
    img.save(path)


def build_gif(frames, target, out_path, max_examples=4):
    to_u8 = lambda x: np.clip(x * 255.0, 0, 255).astype(np.uint8)
    target_np = target.numpy()

    gif_frames = []
    for f in frames:
        f_np = f.numpy()
        rows = []
        n = min(max_examples, f_np.shape[0])
        for i in range(n):
            left = to_u8(target_np[i, ..., 0])
            right = to_u8(f_np[i, ..., 0])
            spacer = np.full((left.shape[0], 2), 255, dtype=np.uint8)
            pair = np.hstack([left, spacer, right])
            rows.append(pair)
        if not rows:
            continue
        canvas = rows[0]
        sep = np.full((2, canvas.shape[1]), 255, dtype=np.uint8)
        for r in rows[1:]:
            canvas = np.vstack([canvas, sep, r])
        gif_frames.append(canvas)

    if gif_frames:
        imageio.mimsave(out_path, gif_frames, duration=0.25)


def main():
    args = parse_args()
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    root = Path(args.artifact_dir)
    ckpt_dir = root / "checkpoints"
    plot_dir = root / "plots"
    gif_dir = root / "gifs"
    for d in (root, ckpt_dir, plot_dir, gif_dir):
        d.mkdir(parents=True, exist_ok=True)

    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)
    x_train = (x_train >= 0.5).astype(np.float32)
    x_train = np.expand_dims(x_train, -1)

    model = CellNet(hidden=128)
    opt = tf.keras.optimizers.Adam(learning_rate=args.lr)

    ckpt = tf.train.Checkpoint(model=model, optimizer=opt)
    ckpt_manager = tf.train.CheckpointManager(ckpt, str(ckpt_dir), max_to_keep=5)

    logs = []
    eval_interval = max(1, args.epochs // 10)

    for epoch in range(1, args.epochs + 1):
        seq_np, save_idx_np = sample_sequences(x_train, args.batch_size, args.num_images, rng)
        seq = tf.convert_to_tensor(seq_np, dtype=tf.float32)

        with tf.GradientTape() as tape:
            recon, target, regional_mem, frames = run_episode(
                model,
                seq,
                save_idx_np,
                steps_per_image=args.steps_per_image,
                recall_steps=args.recall_steps,
                noise_std=args.noise_std,
                training=True,
                mem_leak=args.mem_leak,
            )
            # Deep supervision: supervise the last quarter of recall frames with
            # linearly increasing weight, giving direct gradient at every step
            # instead of only the final frame.
            n_sup = max(1, len(frames) // 4)
            sup_frames = frames[-n_sup:]
            deep_loss = 0.0
            weight_sum = 0.0
            for k, f in enumerate(sup_frames):
                w = float(k + 1)
                deep_loss = deep_loss + w * bce_loss(target, f, pos_weight=2.0)
                weight_sum += w
            deep_loss = deep_loss / weight_sum
            # Dice on the final recall frame optimizes IoU overlap directly.
            dice = dice_loss(target, frames[-1])
            # Anti-collapse: force per-sample specificity via batch contrast.
            contrast = contrastive_recall_loss(
                target, frames[-1], temperature=args.contrast_temp
            )
            mem_entropy = memory_entropy_penalty(regional_mem)
            loss = (
                deep_loss
                + 0.5 * dice
                + args.contrast_weight * contrast
                + 0.05 * mem_entropy
            )

        grads = tape.gradient(loss, model.trainable_weights)
        grads_vars = [(g, v) for g, v in zip(grads, model.trainable_weights) if g is not None]
        if not grads_vars:
            raise ValueError("No gradients produced in exp2 training step.")
        opt.apply_gradients(grads_vars)

        if epoch % eval_interval == 0 or epoch == 1:
            # Honest eval: use FRESH batches (not the training batch) so the
            # logged IoU reflects generalization, not overfit to this step.
            eval_ious, eval_accs, eval_mems = [], [], []
            for _ in range(4):
                es_np, esi_np = sample_sequences(
                    x_train, args.batch_size, args.num_images, rng
                )
                es = tf.convert_to_tensor(es_np, dtype=tf.float32)
                recon_eval, target_eval, mem_eval, _ = run_episode(
                    model,
                    es,
                    esi_np,
                    steps_per_image=args.steps_per_image,
                    recall_steps=args.recall_steps,
                    noise_std=args.noise_std,
                    training=False,
                    mem_leak=args.mem_leak,
                )
                eval_ious.append(float(iou_score(target_eval, recon_eval)))
                eval_accs.append(float(pixel_accuracy(target_eval, recon_eval)))
                eval_mems.append(float(tf.reduce_mean(mem_eval)))
            row = {
                "epoch": epoch,
                "loss": float(loss.numpy()),
                "accuracy": float(np.mean(eval_accs)),
                "iou": float(np.mean(eval_ious)),
                "memory_ones_ratio": float(np.mean(eval_mems)),
            }
            logs.append(row)
            print(
                f"epoch={epoch:04d} loss={row['loss']:.6f} "
                f"acc={row['accuracy']:.4f} iou={row['iou']:.4f} mem1={row['memory_ones_ratio']:.4f}"
            )

        if epoch % args.save_interval == 0 or epoch == args.epochs:
            path = ckpt_manager.save(checkpoint_number=epoch)
            print(f"saved checkpoint -> {path}")

    # Final eval artifacts
    seq_np, save_idx_np = sample_sequences(x_train, args.batch_size, args.num_images, rng)
    seq = tf.convert_to_tensor(seq_np, dtype=tf.float32)
    recon_eval, target_eval, _mem_eval, frames = run_episode(
        model,
        seq,
        save_idx_np,
        steps_per_image=args.steps_per_image,
        recall_steps=args.recall_steps,
        noise_std=args.noise_std,
        training=False,
        mem_leak=args.mem_leak,
    )

    save_plot(logs, plot_dir / "performance_exp2.png")
    print(f"saved plot -> {(plot_dir / 'performance_exp2.png').resolve()}")

    build_gif(frames, target_eval, gif_dir / "recall_examples_exp2.gif", max_examples=4)
    print(f"saved gif -> {(gif_dir / 'recall_examples_exp2.gif').resolve()}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"saved results -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
