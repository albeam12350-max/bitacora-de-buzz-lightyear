import tensorflow as tf


REGION_SIZE = 4  # 4x4 pixel regions -> 28x28 grid splits into 7x7 = 49 regions
MEMORY_BITS = 16  # >= 16 pixels per region, so a 4x4 patch fits without a bottleneck


def extract_neighbor_messages(comm_state):
    """Return flattened 8-neighbor x 8-message features -> 64 dims per cell.

    comm_state: (B, H, W, 8)
    """
    patches = tf.image.extract_patches(
        images=comm_state,
        sizes=[1, 3, 3, 1],
        strides=[1, 1, 1, 1],
        rates=[1, 1, 1, 1],
        padding="SAME",
    )
    # 3x3x8 = 72 channels, center cell is indices [32:40].
    left = patches[..., :32]
    right = patches[..., 40:72]
    return tf.concat([left, right], axis=-1)


def broadcast_region_memory(region_memory, region_size=REGION_SIZE):
    """Expand (B, Rh, Rw, C) regional memory to per-cell (B, Rh*rs, Rw*rs, C).

    Every cell in a 4x4 region sees the same regional memory vector.
    """
    expanded = tf.repeat(region_memory, region_size, axis=1)
    expanded = tf.repeat(expanded, region_size, axis=2)
    return expanded


def make_region_coord_grid(b, h, w, region_size=REGION_SIZE):
    """Per-cell one-hot slot id inside its region -> (B, H, W, region_size**2).

    Instead of 2 continuous (y, x) coords, each cell gets a one-hot vector that
    exactly identifies which of the 16 slots it occupies in its 4x4 region. This
    turns region->pixel decoding into a near-identity lookup ("I am slot k") and
    removes the positional ambiguity the network had to learn.
    """
    n_slots = region_size * region_size
    yy = tf.range(h) % region_size  # (H,)
    xx = tf.range(w) % region_size  # (W,)
    slot_row = tf.tile(tf.reshape(yy, (h, 1)), (1, w))  # (H, W)
    slot_col = tf.tile(tf.reshape(xx, (1, w)), (h, 1))  # (H, W)
    slot_id = slot_row * region_size + slot_col  # (H, W) in [0, n_slots)
    onehot = tf.one_hot(slot_id, depth=n_slots, dtype=tf.float32)  # (H, W, n_slots)
    onehot = tf.reshape(onehot, (1, h, w, n_slots))
    return tf.tile(onehot, (b, 1, 1, 1))


class CellNet(tf.keras.Model):
    """Per-cell shared network.

    Input features per cell:
      1 pixel + 64 neighbor messages + 1 save bit + 1 recall bit
      + 16 regional memory + 16 one-hot intra-region slot id = 99

    Outputs per cell:
      8 message values + 1 pixel value + 16 memory-write proposals = 25

    Memory is regional: the grid is divided into 4x4 pixel regions and each
    region owns a shared continuous 16-value memory. Only the 16 cells inside a
    region propose values for that region; their proposals are averaged.

    The 8 message outputs are tanh values in [-1, 1] that replace comm_state
    each step, and the intra-region position is a 16-way one-hot slot id so the
    region->pixel decoding is a near-identity lookup.
    """

    def __init__(self, hidden=128, name="cell_net"):
        super().__init__(name=name)
        self.out_dim = 8 + 1 + MEMORY_BITS
        self.backbone = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(hidden, 1, activation="relu"),
                tf.keras.layers.Conv2D(hidden // 2, 1, activation="relu"),
                tf.keras.layers.Conv2D(self.out_dim, 1, activation=None),
            ]
        )

    @staticmethod
    def _bit_to_grid(bit_value, b, h, w):
        """Broadcast scalar or (B,) bit values to (B, H, W, 1)."""
        bit = tf.cast(bit_value, tf.float32)
        rank = bit.shape.rank
        if rank == 0:
            bit = tf.reshape(bit, (1, 1, 1, 1))
            return tf.tile(bit, (b, h, w, 1))
        if rank == 1:
            bit = tf.reshape(bit, (b, 1, 1, 1))
            return tf.tile(bit, (1, h, w, 1))
        if rank == 4:
            return bit
        raise ValueError(f"Unsupported bit rank: {rank}")

    def call(self, pixel_input, comm_state, regional_memory, save_bit, recall_bit, training=False):
        b = tf.shape(pixel_input)[0]
        h = tf.shape(pixel_input)[1]
        w = tf.shape(pixel_input)[2]

        neighbor_features = extract_neighbor_messages(comm_state)

        save_grid = self._bit_to_grid(save_bit, b, h, w)
        recall_grid = self._bit_to_grid(recall_bit, b, h, w)
        # Broadcast each region's private memory to its 4x4 block of cells.
        memory_grid = broadcast_region_memory(regional_memory)
        # Intra-region (x, y) position hint so each cell knows its slot (0-3).
        coord_grid = make_region_coord_grid(b, h, w)

        features = tf.concat(
            [pixel_input, neighbor_features, save_grid, recall_grid, memory_grid, coord_grid],
            axis=-1,
        )

        logits = self.backbone(features, training=training)
        # tanh message values in [-1, 1]; the caller replaces comm_state each step.
        msg_delta = tf.tanh(logits[..., 0:8])
        pixel_bit = tf.sigmoid(logits[..., 8:9])
        mem_write_bits = tf.sigmoid(logits[..., 9:9 + MEMORY_BITS])
        return msg_delta, pixel_bit, mem_write_bits


def update_regional_memory_by_consensus(mem_write_bits, region_size=REGION_SIZE):
    """Differentiable per-region memory write via straight-through estimator.

    Forward: majority-style hard bit (mean of the region's write values > 0.5).
    Backward: gradient flows through the soft mean, so the save-phase network
    actually learns WHAT to write. Only the 16 cells inside a region decide it.

    mem_write_bits: (B, H, W, C) -> returns (B, H//rs, W//rs, C).
    """
    b = tf.shape(mem_write_bits)[0]
    h = tf.shape(mem_write_bits)[1]
    w = tf.shape(mem_write_bits)[2]
    c = tf.shape(mem_write_bits)[3]
    rh = h // region_size
    rw = w // region_size
    grid = tf.reshape(mem_write_bits, (b, rh, region_size, rw, region_size, c))
    soft = tf.reduce_mean(grid, axis=[2, 4])  # (B, rh, rw, C), differentiable
    hard = tf.cast(soft > 0.5, tf.float32)
    # Straight-through: forward uses hard bit, backward uses soft gradient.
    return soft + tf.stop_gradient(hard - soft)


def region_consensus_soft(mem_write_bits, region_size=REGION_SIZE):
    """Soft per-region consensus: plain mean of the region's write values.

    Unlike the STE version this stays fully continuous in [0, 1] (no hard
    threshold), so it can be leak-integrated into memory and read back as a
    smooth, high-information signal with clean end-to-end gradients.

    mem_write_bits: (B, H, W, C) -> returns (B, H//rs, W//rs, C).
    """
    b = tf.shape(mem_write_bits)[0]
    h = tf.shape(mem_write_bits)[1]
    w = tf.shape(mem_write_bits)[2]
    c = tf.shape(mem_write_bits)[3]
    rh = h // region_size
    rw = w // region_size
    grid = tf.reshape(mem_write_bits, (b, rh, region_size, rw, region_size, c))
    return tf.reduce_mean(grid, axis=[2, 4])  # (B, rh, rw, C)
