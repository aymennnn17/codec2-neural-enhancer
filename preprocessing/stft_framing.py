import numpy as np
import soundfile as sf
from pathlib import Path

FRAME_LEN = 256   # 32ms at 8kHz
HOP_LEN = 64       # 8ms at 8kHz, 75% overlap
FFT_LEN = 256


def hann_window(frame_len=FRAME_LEN):
    return np.hanning(frame_len)


def stft_forward(audio, frame_len=FRAME_LEN, hop_len=HOP_LEN):
    """Causal STFT: frame 0 starts at sample 0, no centering/future lookahead.
    Returns complex spectrogram, shape (n_frames, fft_bins)."""
    window = hann_window(frame_len)

    # pad end so we get complete frames (causal -> only pad the tail)
    n_samples = len(audio)
    n_frames = 1 + (n_samples - frame_len) // hop_len if n_samples >= frame_len else 0
    pad_needed = frame_len + (n_frames) * hop_len - n_samples if n_frames > 0 else frame_len - n_samples
    # simpler: compute how many frames fit with padding
    n_frames = int(np.ceil((n_samples - frame_len) / hop_len)) + 1
    total_needed = frame_len + (n_frames - 1) * hop_len
    if total_needed > n_samples:
        audio = np.pad(audio, (0, total_needed - n_samples))

    frames = np.stack([
        audio[i * hop_len : i * hop_len + frame_len] * window
        for i in range(n_frames)
    ])
    spec = np.fft.rfft(frames, n=FFT_LEN, axis=-1)
    return spec, n_samples  # n_samples = original length, for trimming later


def istft_overlap_add(spec, n_samples, frame_len=FRAME_LEN, hop_len=HOP_LEN):
    """Inverse STFT via overlap-add. Reconstructs time-domain audio from spec."""
    window = hann_window(frame_len)
    n_frames = spec.shape[0]
    total_len = frame_len + (n_frames - 1) * hop_len

    out = np.zeros(total_len)
    win_sum = np.zeros(total_len)

    frames_time = np.fft.irfft(spec, n=FFT_LEN, axis=-1)[:, :frame_len]

    for i in range(n_frames):
        start = i * hop_len
        out[start:start + frame_len] += frames_time[i] * window
        win_sum[start:start + frame_len] += window ** 2

    win_sum[win_sum < 1e-8] = 1e-8
    out = out / win_sum

    return out[:n_samples]


if __name__ == "__main__":
    exp = Path("data/pairs")
    audio, sr = sf.read(exp / "decoded_aligned.wav")

    spec, n_samples = stft_forward(audio)
    print(f"Input samples: {n_samples}")
    print(f"Spectrogram shape: {spec.shape}  (n_frames, freq_bins)")
    expected_frames = n_samples / HOP_LEN
    print(f"Expected n_frames ≈ {expected_frames:.1f}")

    reconstructed = istft_overlap_add(spec, n_samples)
    print(f"Reconstructed samples: {len(reconstructed)}")

    # QA check: reconstruction error
    error = np.abs(audio - reconstructed)
    print(f"Max reconstruction error: {error.max():.6f}")
    print(f"Mean reconstruction error: {error.mean():.6f}")

    sf.write(exp / "reconstructed_test.wav", reconstructed, sr)
    print("Saved reconstructed_test.wav for a listen-check too")