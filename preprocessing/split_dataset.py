import shutil
from pathlib import Path

ALIGNED_DIR = Path("data/aligned")
SPLIT_DIR = Path("data/split")

# speaker-level split -- no speaker appears in more than one split
SPEAKER_SPLIT = {
    "1034": "train",
    "1040": "train",
    "1088": "train",
    "1116": "val",
    "1183": "test",
}

for split in ["train", "val", "test"]:
    (SPLIT_DIR / split).mkdir(parents=True, exist_ok=True)


def get_speaker_id(filename: str) -> str:
    """Filenames look like '1034_1034_121119_000044_000001_clean.wav'
    -- speaker ID is the first underscore-separated token."""
    return filename.split("_")[0]


if __name__ == "__main__":
    files = sorted(ALIGNED_DIR.glob("*.wav"))
    print(f"Found {len(files)} files in {ALIGNED_DIR}\n")

    counts = {"train": 0, "val": 0, "test": 0}
    unmatched = []

    for f in files:
        spk = get_speaker_id(f.name)
        split = SPEAKER_SPLIT.get(spk)

        if split is None:
            unmatched.append(f.name)
            continue

        dest = SPLIT_DIR / split / f.name
        shutil.copy(f, dest)
        counts[split] += 1

    print("Split summary:")
    for split, count in counts.items():
        speakers_in_split = [s for s, sp in SPEAKER_SPLIT.items() if sp == split]
        print(f"  {split:5s}: {count:3d} files  (speakers: {', '.join(speakers_in_split)})")

    if unmatched:
        print(f"\nWARNING: {len(unmatched)} files had no speaker match:")
        for name in unmatched:
            print(f"  {name}")

    # sanity check: no speaker overlap across splits
    print("\nSpeaker overlap check:")
    all_ok = True
    seen_speakers = {"train": set(), "val": set(), "test": set()}
    for f in files:
        spk = get_speaker_id(f.name)
        split = SPEAKER_SPLIT.get(spk)
        if split:
            seen_speakers[split].add(spk)

    train_val = seen_speakers["train"] & seen_speakers["val"]
    train_test = seen_speakers["train"] & seen_speakers["test"]
    val_test = seen_speakers["val"] & seen_speakers["test"]

    if train_val or train_test or val_test:
        print(f"  FAIL: overlap detected -- train/val: {train_val}, train/test: {train_test}, val/test: {val_test}")
        all_ok = False
    else:
        print("  PASS: no speaker appears in more than one split")