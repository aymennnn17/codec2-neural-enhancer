import soundfile as sf
from pathlib import Path
import shutil

base = Path('/mnt/c/Users/HP/Downloads/LibriTTS_R/train-clean-100')

all_speakers = sorted([d.name for d in base.iterdir() if d.is_dir()])
speakers = all_speakers[:100]
print(f"Selected {len(speakers)} speakers\n")

out_dir = Path('data/raw')
out_dir.mkdir(parents=True, exist_ok=True)

# clear previous batch
for f in out_dir.glob('*.wav'):
    f.unlink()

selected = []
thin_speakers = []

for spk in speakers:
    spk_dir = base / spk
    wavs = list(spk_dir.rglob('*.wav'))
    candidates = [(sf.info(w).duration, w) for w in wavs]
    candidates = [(d, w) for d, w in candidates if 2.0 <= d <= 5.0]
    candidates.sort(reverse=True)

    picked = candidates[:3]
    if len(picked) < 3:
        thin_speakers.append((spk, len(picked)))

    for dur, wav_path in picked:
        dest_name = f"{spk}_{wav_path.name}"
        dest_path = out_dir / dest_name
        shutil.copy(wav_path, dest_path)
        selected.append((spk, dur, dest_name))

print(f"Total files selected: {len(selected)}")
if thin_speakers:
    print(f"\n{len(thin_speakers)} speakers had fewer than 3 files in range:")
    for spk, count in thin_speakers:
        print(f"  {spk}: {count} files")