import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))  # so we can import preprocessing/

import numpy as np
import tensorflow as tf
import soundfile as sf
from tensorflow.keras import layers, Model

from preprocessing.stft_framing import stft_forward, istft_overlap_add, FRAME_LEN, HOP_LEN, FFT_LEN

FFT_BINS = 129
LSTM_UNITS = 64


class DTLNStage1(Model):
    def __init__(self, units=LSTM_UNITS, freq_bins=FFT_BINS):
        super().__init__()
        self.lstm1 = layers.LSTM(units, return_sequences=True, name="stage1_lstm1")
        self.lstm2 = layers.LSTM(units, return_sequences=True, name="stage1_lstm2")
        self.mask_dense = layers.Dense(freq_bins, activation="sigmoid", name="stage1_mask")

    def call(self, mag_input):
        x = self.lstm1(mag_input)
        x = self.lstm2(x)
        return self.mask_dense(x)


class DTLNStage2(Model):
    def __init__(self, units=LSTM_UNITS, frame_len=FRAME_LEN):
        super().__init__()
        self.lstm1 = layers.LSTM(units, return_sequences=True, name="stage2_lstm1")
        self.lstm2 = layers.LSTM(units, return_sequences=True, name="stage2_lstm2")
        self.refine_dense = layers.Dense(frame_len, activation="tanh", name="stage2_refine")

    def call(self, time_input):
        x = self.lstm1(time_input)
        x = self.lstm2(x)
        return self.refine_dense(x)


class DTLNCombined:
    """Wires stage1 (freq-domain masking) + stage2 (time-domain refinement)
    together, matching the DTLN architecture from the plan."""

    def __init__(self):
        self.stage1 = DTLNStage1()
        self.stage2 = DTLNStage2()

    def process(self, audio: np.ndarray):
        """Full pipeline: raw audio -> STFT -> mask -> per-frame time domain
        -> stage2 refine -> overlap-add -> output audio."""
        spec, n_samples = stft_forward(audio)          # (n_frames, 129) complex
        magnitude = np.abs(spec)
        phase = np.angle(spec)

        mag_input = magnitude[np.newaxis, ...].astype(np.float32)  # (1, n_frames, 129)
        mask = self.stage1(mag_input).numpy()[0]                   # (n_frames, 129)

        masked_mag = magnitude * mask
        masked_spec = masked_mag * np.exp(1j * phase)               # reapply original phase

        # per-frame time domain (NOT overlap-added yet -- stage2 operates per-frame)
        frames_time = np.fft.irfft(masked_spec, n=FFT_LEN, axis=-1)[:, :FRAME_LEN]

        time_input = frames_time[np.newaxis, ...].astype(np.float32)  # (1, n_frames, 256)
        refined_frames = self.stage2(time_input).numpy()[0]            # (n_frames, 256)

        # now overlap-add the refined frames into continuous audio
        output_spec_equivalent = np.fft.rfft(refined_frames, n=FFT_LEN, axis=-1)
        output_audio = istft_overlap_add(output_spec_equivalent, n_samples)

        return output_audio


if __name__ == "__main__":
    model = DTLNCombined()

    audio, sr = sf.read("data/pairs/decoded_aligned.wav")
    print(f"Input audio: {len(audio)} samples, {sr} Hz")

    output = model.process(audio)
    print(f"Output audio: {len(output)} samples")

    assert len(output) == len(audio), "Shape mismatch! Output length must match input length"
    print("Shape check PASSED: output length matches input length")

    sf.write("experiments/model_pass_test.wav", output, sr)
    print("Saved experiments/model_pass_test.wav (untrained model, will sound like noise)")