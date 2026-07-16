import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import time
import numpy as np
import tensorflow as tf
import soundfile as sf

from models.dtln_tf import DTLNModel
from models.losses import stage_a_loss, si_sdr_loss

TRAIN_DIR = Path("data/split/train")
VAL_DIR = Path("data/split/val")
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8


def load_pairs(split_dir: Path):
    clean_files = sorted(split_dir.glob("*_clean.wav"))
    pairs = []
    for clean_path in clean_files:
        stem = clean_path.name.replace("_clean.wav", "")
        codec2_path = split_dir / f"{stem}_codec2.wav"
        if not codec2_path.exists():
            continue
        clean, sr = sf.read(clean_path)
        decoded, _ = sf.read(codec2_path)
        pairs.append((stem, clean.astype(np.float32), decoded.astype(np.float32), sr))
    return pairs


def make_batches(pairs, batch_size):
    batches = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        max_len = max(len(decoded) for _, _, decoded, _ in chunk)

        clean_batch = np.zeros((len(chunk), max_len), dtype=np.float32)
        decoded_batch = np.zeros((len(chunk), max_len), dtype=np.float32)
        lengths = []

        for j, (stem, clean, decoded, sr) in enumerate(chunk):
            n = len(decoded)
            clean_batch[j, :n] = clean[:n]
            decoded_batch[j, :n] = decoded
            lengths.append(n)

        batches.append((clean_batch, decoded_batch, lengths))
    return batches


def masked_loss(clean_t, output_t, lengths):
    losses = []
    for i, length in enumerate(lengths):
        out_len = min(length, output_t.shape[-1])
        c = clean_t[i:i+1, :out_len]
        o = output_t[i:i+1, :out_len]
        losses.append(stage_a_loss(c, o))
    return tf.reduce_mean(tf.stack(losses))


def masked_sdr(clean_t, output_t, lengths):
    sdrs = []
    for i, length in enumerate(lengths):
        out_len = min(length, output_t.shape[-1])
        c = clean_t[i:i+1, :out_len]
        o = output_t[i:i+1, :out_len]
        sdrs.append(-si_sdr_loss(c, o))
    return tf.reduce_mean(tf.stack(sdrs))


if __name__ == "__main__":
    train_pairs = load_pairs(TRAIN_DIR)
    val_pairs = load_pairs(VAL_DIR)
    print(f"Loaded {len(train_pairs)} training pairs, {len(val_pairs)} validation pairs")

    train_batches = make_batches(train_pairs, BATCH_SIZE)
    val_batches = make_batches(val_pairs, BATCH_SIZE)
    print(f"Batched into {len(train_batches)} train batches, {len(val_batches)} val batches "
          f"(batch size {BATCH_SIZE})\n")

    model = DTLNModel()

    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=1e-3, decay_steps=len(train_batches) * 20,
        decay_rate=0.85, staircase=True,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    _ = model(tf.constant(train_batches[0][1], dtype=tf.float32))
    trainable_vars = model.trainable_variables
    print(f"Total trainable variables: {len(trainable_vars)}\n")

    n_epochs = 60
    checkpoint_every = 5
    start_time = time.time()

    for epoch in range(n_epochs):
        epoch_train_losses = []
        for clean_batch, decoded_batch, lengths in train_batches:
            decoded_t = tf.constant(decoded_batch, dtype=tf.float32)
            clean_t = tf.constant(clean_batch, dtype=tf.float32)

            with tf.GradientTape() as tape:
                output = model(decoded_t)
                loss = masked_loss(clean_t, output, lengths)

            grads = tape.gradient(loss, trainable_vars)
            optimizer.apply_gradients(zip(grads, trainable_vars))
            epoch_train_losses.append(loss.numpy())

        avg_train_loss = np.mean(epoch_train_losses)
        elapsed_min = (time.time() - start_time) / 60

        print(f"[{elapsed_min:6.1f} min] Epoch {epoch:4d} finished, train_loss={avg_train_loss:.4f}", flush=True)

        if epoch % 5 == 0 or epoch == n_epochs - 1:
            val_losses, val_sdrs = [], []
            for clean_batch, decoded_batch, lengths in val_batches:
                decoded_t = tf.constant(decoded_batch, dtype=tf.float32)
                clean_t = tf.constant(clean_batch, dtype=tf.float32)
                output = model(decoded_t)
                val_losses.append(masked_loss(clean_t, output, lengths).numpy())
                val_sdrs.append(masked_sdr(clean_t, output, lengths).numpy())

            avg_val_loss = np.mean(val_losses)
            avg_val_sdr = np.mean(val_sdrs)
            print(f"  --> val_loss={avg_val_loss:.4f}  val_SI-SDR={avg_val_sdr:.2f} dB")

        if epoch % checkpoint_every == 0 or epoch == n_epochs - 1:
            ckpt_path = CHECKPOINT_DIR / f"dtln_epoch{epoch}.weights.h5"
            model.save_weights(ckpt_path)
            print(f"  -> saved checkpoint: {ckpt_path}")

    model.save_weights(CHECKPOINT_DIR / "dtln_latest.weights.h5")
    print(f"\nTraining complete. Total time: {(time.time()-start_time)/60:.1f} min")