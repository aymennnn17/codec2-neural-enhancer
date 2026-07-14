import numpy as np
import soundfile as sf
from scipy.signal import correlate
from pathlib import Path


def envelope(x, win=160):
    energy = np.convolve(x**2, np.ones(win) / win, mode='same')
    return np.sqrt(energy)


def estimate_delay(clean, decoded, win=160):
    env_clean = envelope(clean, win)
    env_decoded = envelope(decoded, win)
    corr = correlate(env_decoded, env_clean, mode='full')
    lag = np.argmax(corr) - (len(env_clean) - 1)
    return lag


def align_pair(clean, decoded, lag):
    """Trim clean/decoded so they're sample-aligned, given decoded is `lag` samples
    ahead (lag > 0) or behind (lag < 0) relative to clean."""
    if lag > 0:
        decoded = decoded[lag:]
    elif lag < 0:
        clean = clean[-lag:]
    n = min(len(clean), len(decoded))
    return clean[:n], decoded[:n]


if __name__ == "__main__":
    exp = Path("experiments")
    clean, sr = sf.read(exp / "clean_8k.wav")
    decoded, _ = sf.read(exp / "decoded_3200.wav")

    lag = estimate_delay(clean, decoded)
    print(f"Estimated delay: {lag} samples ({lag/sr*1000:.2f} ms)")

    clean_aligned, decoded_aligned = align_pair(clean, decoded, lag)
    print(f"Aligned lengths -> clean: {len(clean_aligned)}, decoded: {len(decoded_aligned)}")

    out_dir = Path("data/pairs")
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / "clean_aligned.wav", clean_aligned, sr)
    sf.write(out_dir / "decoded_aligned.wav", decoded_aligned, sr)
    print(f"Saved aligned pair to {out_dir}/")