import numpy as np
import soundfile as sf
from scipy.signal import correlate

def envelope(x, win=160):  # 160 samples = 20ms at 8kHz, matches codec2 frame size
    energy = np.convolve(x**2, np.ones(win)/win, mode='same')
    return np.sqrt(energy)

clean, sr = sf.read('experiments/clean_8k.wav')
decoded, _ = sf.read('experiments/decoded_3200.wav')

env_clean = envelope(clean)
env_decoded = envelope(decoded)

corr = correlate(env_decoded, env_clean, mode='full')
lag = np.argmax(corr) - (len(env_clean) - 1)

print(f"Estimated delay (envelope-based): {lag} samples ({lag/sr*1000:.2f} ms)")