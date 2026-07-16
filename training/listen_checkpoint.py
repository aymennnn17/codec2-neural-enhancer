import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
import soundfile as sf

from models.dtln_tf import DTLNModel

CHECKPOINT_PATH = Path("checkpoints/dtln_epoch40.weights.h5")
VAL_DIR = Path("data/split/val")
OUT_DIR = Path("experiments/epoch40_listen")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_pairs(split_dir: Path):
    clean_files = sorted(split_dir.glob("*_clean.wav"))
    pairs = []
    for clean_path in clean_files:
        stem = clean_path.name.replace("_clean.wav", "")
        codec2_path = split_dir / f"{stem}_codec2.wav"
        if not codec2_path.exists():
            continue
        clean, sr = sf.read(clean_path)
        decoded, _ = sf.read(codec2_path)
        pairs.append((stem, clean.astype(np.float32), decoded.astype(np.float32), sr))
    return pairs


if __name__ == "__main__":
    val_pairs = load_pairs(VAL_DIR)
    print(f"Loaded {len(val_pairs)} validation pairs")

    model = DTLNModel()

    # build the model's weights first with a dummy forward pass (required
    # before load_weights can match shapes), then load the trained checkpoint
    _ = model(tf.constant(val_pairs[0][2][np.newaxis, :], dtype=tf.float32))
    model.load_weights(CHECKPOINT_PATH)
    print(f"Loaded checkpoint: {CHECKPOINT_PATH}\n")

    # save a handful of examples -- clean, raw codec2, and model output side by side
    n_examples = 5
    for stem, clean, decoded, sr in val_pairs[:n_examples]:
        decoded_t = tf.constant(decoded[np.newaxis, :], dtype=tf.float32)
        output = model(decoded_t).numpy()[0]

        sf.write(OUT_DIR / f"{stem}_1_clean.wav", clean, sr)
        sf.write(OUT_DIR / f"{stem}_2_codec2_raw.wav", decoded[:len(output)], sr)
        sf.write(OUT_DIR / f"{stem}_3_model_output.wav", output, sr)
        print(f"Saved 3 files for {stem}")

    print(f"\nAll files saved to {OUT_DIR}/")