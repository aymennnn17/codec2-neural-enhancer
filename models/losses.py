import tensorflow as tf


def si_sdr_loss(reference, estimate, eps=1e-8):
    """Scale-Invariant SDR loss. Higher SI-SDR = better, so we return -SI-SDR
    to use as a loss (minimizing loss = maximizing SI-SDR)."""
    reference = tf.cast(reference, tf.float32)
    estimate = tf.cast(estimate, tf.float32)

    # zero-mean (standard SI-SDR practice)
    reference = reference - tf.reduce_mean(reference, axis=-1, keepdims=True)
    estimate = estimate - tf.reduce_mean(estimate, axis=-1, keepdims=True)

    # project estimate onto reference direction
    dot = tf.reduce_sum(reference * estimate, axis=-1, keepdims=True)
    ref_energy = tf.reduce_sum(reference ** 2, axis=-1, keepdims=True) + eps
    proj = (dot / ref_energy) * reference

    noise = estimate - proj

    ratio = tf.reduce_sum(proj ** 2, axis=-1) / (tf.reduce_sum(noise ** 2, axis=-1) + eps)
    si_sdr = 10.0 * tf.math.log(ratio + eps) / tf.math.log(10.0)

    return -tf.reduce_mean(si_sdr)  # negative so lower loss = higher SI-SDR


def stft_magnitude_loss(reference, estimate, frame_len=512, hop_len=128):
    """Single-resolution STFT magnitude loss (L1 + log-magnitude L1),
    the building block for multi-res STFT loss."""
    reference = tf.cast(reference, tf.float32)
    estimate = tf.cast(estimate, tf.float32)

    ref_stft = tf.signal.stft(reference, frame_length=frame_len, frame_step=hop_len)
    est_stft = tf.signal.stft(estimate, frame_length=frame_len, frame_step=hop_len)

    ref_mag = tf.abs(ref_stft)
    est_mag = tf.abs(est_stft)

    # spectral convergence (L1 on linear magnitude)
    sc_loss = tf.reduce_mean(tf.abs(ref_mag - est_mag))

    # log-magnitude L1 (perceptually more meaningful)
    log_loss = tf.reduce_mean(tf.abs(
        tf.math.log(ref_mag + 1e-7) - tf.math.log(est_mag + 1e-7)
    ))

    return sc_loss + log_loss


def multi_res_stft_loss(reference, estimate):
    """Sum of STFT magnitude losses at multiple resolutions -- catches both
    coarse spectral shape and fine detail."""
    configs = [
        (512, 128),   # coarser resolution
        (256, 64),    # matches our enhancer's native framing
        (1024, 256),  # finer frequency resolution
    ]
    total = 0.0
    for frame_len, hop_len in configs:
        total += stft_magnitude_loss(reference, estimate, frame_len, hop_len)
    return total / len(configs)


def stage_a_loss(reference, estimate, si_sdr_weight=1.0, stft_weight=1.0):
    """Combined Stage-A loss: multi-res STFT + SI-SDR, per the plan."""
    sdr = si_sdr_loss(reference, estimate)
    stft = multi_res_stft_loss(reference, estimate)
    return si_sdr_weight * sdr + stft_weight * stft


if __name__ == "__main__":
    import soundfile as sf
    import numpy as np

    clean, sr = sf.read("data/pairs/clean_aligned.wav")
    decoded, _ = sf.read("data/pairs/decoded_aligned.wav")

    clean_t = tf.constant(clean[np.newaxis, :], dtype=tf.float32)
    decoded_t = tf.constant(decoded[np.newaxis, :], dtype=tf.float32)

    print("--- Component breakdown ---")
    print(f"SI-SDR loss (clean, clean)   = {si_sdr_loss(clean_t, clean_t).numpy():.4f}")
    print(f"SI-SDR loss (clean, decoded) = {si_sdr_loss(clean_t, decoded_t).numpy():.4f}")
    print(f"STFT loss   (clean, clean)   = {multi_res_stft_loss(clean_t, clean_t).numpy():.6f}  (expected: ~0)")
    print(f"STFT loss   (clean, decoded) = {multi_res_stft_loss(clean_t, decoded_t).numpy():.6f}  (expected: > 0)")

    print("\n--- Combined (Stage-A) ---")
    print(f"Loss(clean, clean)   = {stage_a_loss(clean_t, clean_t).numpy():.4f}")
    print(f"Loss(clean, decoded) = {stage_a_loss(clean_t, decoded_t).numpy():.4f}")
    print(f"\nDirection check: loss(clean,clean) << loss(clean,decoded)? "
          f"{stage_a_loss(clean_t, clean_t).numpy() < stage_a_loss(clean_t, decoded_t).numpy()}")