import soundfile as sf
from pathlib import Path
import shutil

base = Path('/mnt/c/Users/HP/Downloads/LibriTTS_R/train-clean-100')
speakers = ['1034', '1040', '1183', '1088', '1116']
out_dir = Path('data/raw')
out_dir.mkdir(parents=True, exist_ok=True)

# clear out previous batch selection first, since we're replacing 1081's file
if out_dir.exists():
    for f in out_dir.glob('*.wav'):
        f.unlink()

selected = []

for spk in speakers:
    spk_dir = base / spk
    wavs = list(spk_dir.rglob('*.wav'))
    candidates = [(sf.info(w).duration, w) for w in wavs]
    candidates = [(d, w) for d, w in candidates if 2.0 <= d <= 5.0]
    candidates.sort(reverse=True)

    picked = candidates[:3]
    for dur, wav_path in picked:
        dest_name = f"{spk}_{wav_path.name}"
        dest_path = out_dir / dest_name
        shutil.copy(wav_path, dest_path)
        selected.append((spk, dur, dest_name))

print(f"Total files selected: {len(selected)}\n")
for spk, dur, name in selected:
    print(f"  speaker {spk}  {dur:.2f}s  {name}")