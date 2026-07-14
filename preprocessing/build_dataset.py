import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import soundfile as sf
import numpy as np
from scipy.signal import correlate

from preprocessing.resample_audio import load_audio, resample_audio, save_audio
from preprocessing.codec2_process import wav_to_raw, raw_to_wav, codec2_encode, codec2_decode
from preprocessing.align_pairs import estimate_delay, align_pair

RAW_DIR = Path("data/raw")
CLEAN_8K_DIR = Path("data/clean_8k")
CODEC2_DIR = Path("data/codec2")
PAIRS_DIR = Path("data/aligned")
TMP_DIR = Path("data/_tmp")

for d in [CLEAN_8K_DIR, CODEC2_DIR, PAIRS_DIR, TMP_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def process_file(wav_path: Path):
    stem = wav_path.stem  # e.g. "1034_1034_121119_000064_000006"

    # 1. resample to 8kHz
    audio, sr = load_audio(wav_path)
    audio_8k = resample_audio(audio, orig_sr=sr, target_sr=8000)
    clean_8k_path = CLEAN_8K_DIR / f"{stem}.wav"
    save_audio(clean_8k_path, audio_8k, 8000)

    # 2. codec2 encode/decode (via raw PCM intermediate files in tmp)
    clean_raw = TMP_DIR / f"{stem}_clean.raw"
    bitstream = TMP_DIR / f"{stem}.bit"
    decoded_raw = TMP_DIR / f"{stem}_decoded.raw"
    codec2_wav_path = CODEC2_DIR / f"{stem}.wav"

    sr_check = wav_to_raw(clean_8k_path, clean_raw)
    codec2_encode(clean_raw, bitstream)
    codec2_decode(bitstream, decoded_raw)
    raw_to_wav(decoded_raw, codec2_wav_path, sr=8000)

    # 3. align
    clean, sr = sf.read(clean_8k_path)
    decoded, _ = sf.read(codec2_wav_path)

    lag = estimate_delay(clean, decoded)
    clean_aligned, decoded_aligned = align_pair(clean, decoded, lag)

    sf.write(PAIRS_DIR / f"{stem}_clean.wav", clean_aligned, 8000)
    sf.write(PAIRS_DIR / f"{stem}_codec2.wav", decoded_aligned, 8000)

    return stem, lag, len(clean_aligned)


if __name__ == "__main__":
    wav_files = sorted(RAW_DIR.glob("*.wav"))
    print(f"Found {len(wav_files)} files to process\n")

    results = []
    failures = []

    for wav_path in wav_files:
        try:
            stem, lag, length = process_file(wav_path)
            results.append((stem, lag, length))
            print(f"OK   {stem}  delay={lag} samples  aligned_len={length}")
        except Exception as e:
            failures.append((wav_path.name, str(e)))
            print(f"FAIL {wav_path.name}: {e}")

    print(f"\n{len(results)} succeeded, {len(failures)} failed")
    if failures:
        print("\nFailures:")
        for name, err in failures:
            print(f"  {name}: {err}")