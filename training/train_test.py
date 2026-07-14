import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
import soundfile as sf

from models.dtln_tf import DTLNModel
from models.losses import stage_a_loss, si_sdr_loss


if __name__ == "__main__":
    clean, sr = sf.read("data/pairs/clean_aligned.wav")
    decoded, _ = sf.read("data/pairs/decoded_aligned.wav")

    clean_t = tf.constant(clean[np.newaxis, :], dtype=tf.float32)
    decoded_t = tf.constant(decoded[np.newaxis, :], dtype=tf.float32)

    model = DTLNModel()
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

    _ = model(decoded_t)  # build weights
    trainable_vars = model.trainable_variables
    print(f"Total trainable variables: {len(trainable_vars)}")

    n_epochs = 500
    losses = []

    for epoch in range(n_epochs):
        with tf.GradientTape() as tape:
            output = model(decoded_t)
            clean_trimmed = clean_t[:, :output.shape[-1]]
            loss = stage_a_loss(clean_trimmed, output)

        grads = tape.gradient(loss, trainable_vars)
        optimizer.apply_gradients(zip(grads, trainable_vars))
        losses.append(loss.numpy())

        if epoch % 25 == 0 or epoch == n_epochs - 1:
            sdr = -si_sdr_loss(clean_trimmed, output).numpy()  # flip sign back to normal SI-SDR
            print(f"Epoch {epoch:4d}  Loss: {loss.numpy():.4f}  SI-SDR: {sdr:.2f} dB")

    print(f"\nFirst loss: {losses[0]:.4f}")
    print(f"Last loss:  {losses[-1]:.4f}")
    print(f"Trend: {'DOWN (good)' if losses[-1] < losses[0] else 'UP or flat (problem)'}")

    final_output = model(decoded_t).numpy()[0]
    sf.write("experiments/overfit_test.wav", final_output, sr)
    print("Saved experiments/overfit_test.wav")