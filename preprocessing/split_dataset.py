import shutil
from pathlib import Path

ALIGNED_DIR = Path("data/aligned")
SPLIT_DIR = Path("data/split")

# collect actual speaker IDs present in the aligned data (not the original 100 --
# some had 0 files and got dropped)
files = sorted(ALIGNED_DIR.glob("*_clean.wav"))
all_speakers = sorted(set(f.name.split("_")[0] for f in files))
print(f"Found {len(all_speakers)} speakers with data\n")

n = len(all_speakers)
n_train = int(n * 0.8)
n_val = int(n * 0.1)

TRAIN_SPEAKERS = all_speakers[:n_train]
VAL_SPEAKERS = all_speakers[n_train:n_train + n_val]
TEST_SPEAKERS = all_speakers[n_train + n_val:]

SPEAKER_SPLIT = {}
for s in TRAIN_SPEAKERS:
    SPEAKER_SPLIT[s] = "train"
for s in VAL_SPEAKERS:
    SPEAKER_SPLIT[s] = "val"
for s in TEST_SPEAKERS:
    SPEAKER_SPLIT[s] = "test"

for split in ["train", "val", "test"]:
    (SPLIT_DIR / split).mkdir(parents=True, exist_ok=True)
    for f in (SPLIT_DIR / split).glob("*.wav"):
        f.unlink()


def get_speaker_id(filename: str) -> str:
    return filename.split("_")[0]


if __name__ == "__main__":
    all_files = sorted(ALIGNED_DIR.glob("*.wav"))
    print(f"Found {len(all_files)} total files (clean + codec2) in {ALIGNED_DIR}\n")

    counts = {"train": 0, "val": 0, "test": 0}
    for f in all_files:
        spk = get_speaker_id(f.name)
        split = SPEAKER_SPLIT.get(spk)
        if split is None:
            continue
        shutil.copy(f, SPLIT_DIR / split / f.name)
        counts[split] += 1

    print("Split summary:")
    for split, count in counts.items():
        n_spk = len([s for s, sp in SPEAKER_SPLIT.items() if sp == split])
        print(f"  {split:5s}: {count:3d} files  ({n_spk} speakers)")

    seen = {"train": set(), "val": set(), "test": set()}
    for f in all_files:
        spk = get_speaker_id(f.name)
        split = SPEAKER_SPLIT.get(spk)
        if split:
            seen[split].add(spk)

    overlap = (seen["train"] & seen["val"]) | (seen["train"] & seen["test"]) | (seen["val"] & seen["test"])
    print(f"\nSpeaker overlap check: {'FAIL - ' + str(overlap) if overlap else 'PASS'}")