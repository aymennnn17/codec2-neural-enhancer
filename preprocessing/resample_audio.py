import librosa
import soundfile as sf
from pathlib import Path


def load_audio(path: Path, sr: int | None = None, mono: bool = True):
    """Load audio from disk. sr=None preserves the file's native sample rate."""
    audio, sample_rate = librosa.load(path, sr=sr, mono=mono)
    return audio, sample_rate


def resample_audio(audio, orig_sr: int, target_sr: int):
    """Resample audio array from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def save_audio(path: Path, audio, sr: int):
    """Save audio array to disk at the given sample rate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr)


if __name__ == "__main__":
    input_file = Path("experiments/clean.wav")
    output_file = Path("experiments/clean_8k.wav")
    target_sr = 8000

    audio, sample_rate = load_audio(input_file)
    print(f"Original Sample Rate: {sample_rate} Hz")
    print(f"Number of Samples: {len(audio)}")

    audio_resampled = resample_audio(audio, orig_sr=sample_rate, target_sr=target_sr)
    save_audio(output_file, audio_resampled, target_sr)
    print(f"Saved resampled audio to {output_file}")