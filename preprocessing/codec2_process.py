import subprocess
import numpy as np
import soundfile as sf
from pathlib import Path


def wav_to_raw(wav_path: Path, raw_path: Path):
    """Convert a wav file to raw 16-bit signed PCM (what c2enc expects)."""
    audio, sr = sf.read(wav_path, dtype="int16")
    audio.tofile(raw_path)
    return sr


def raw_to_wav(raw_path: Path, wav_path: Path, sr: int = 8000):
    """Convert raw 16-bit signed PCM back to a wav file."""
    audio = np.fromfile(raw_path, dtype=np.int16)
    sf.write(wav_path, audio, sr)


def codec2_encode(raw_in: Path, bit_out: Path, mode: str = "3200"):
    subprocess.run(["c2enc", mode, str(raw_in), str(bit_out)], check=True)


def codec2_decode(bit_in: Path, raw_out: Path, mode: str = "3200"):
    subprocess.run(["c2dec", mode, str(bit_in), str(raw_out)], check=True)


if __name__ == "__main__":
    exp = Path("experiments")

    clean_wav = exp / "clean_8k.wav"
    clean_raw = exp / "clean_8k.raw"
    bitstream = exp / "clean_3200.bit"
    decoded_raw = exp / "decoded_3200.raw"
    decoded_wav = exp / "decoded_3200.wav"

    sr = wav_to_raw(clean_wav, clean_raw)
    print(f"Converted {clean_wav} -> {clean_raw} ({sr} Hz)")

    codec2_encode(clean_raw, bitstream)
    print(f"Encoded -> {bitstream}")

    codec2_decode(bitstream, decoded_raw)
    print(f"Decoded -> {decoded_raw}")

    raw_to_wav(decoded_raw, decoded_wav, sr=sr)
    print(f"Converted back to {decoded_wav}")