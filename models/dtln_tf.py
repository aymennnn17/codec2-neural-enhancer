import tensorflow as tf
from tensorflow.keras import layers, Model

FRAME_LEN = 256
HOP_LEN = 64
FFT_LEN = 256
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


class DTLNModel(Model):
    """Fully TF-native, end-to-end differentiable DTLN model.
    All framing/STFT/iSTFT ops use tf.signal, so gradients flow through
    the entire pipeline from raw audio in to raw audio out."""

    def __init__(self):
        super().__init__()
        self.stage1 = DTLNStage1()
        self.stage2 = DTLNStage2()
        self.window_fn = tf.signal.hann_window

    def call(self, audio):
        """audio: (batch, n_samples) float32 -> returns (batch, n_samples) float32"""

        # forward STFT (tf.signal handles framing + windowing internally)
        stft = tf.signal.stft(
            audio,
            frame_length=FRAME_LEN,
            frame_step=HOP_LEN,
            fft_length=FFT_LEN,
            window_fn=self.window_fn,
        )  # (batch, n_frames, 129) complex64

        magnitude = tf.abs(stft)
        phase = tf.math.angle(stft)

        mask = self.stage1(magnitude)  # (batch, n_frames, 129)

        masked_mag = magnitude * mask
        masked_complex = tf.complex(
            masked_mag * tf.cos(phase),
            masked_mag * tf.sin(phase),
        )

        # per-frame time domain via inverse FFT (not yet overlap-added --
        # stage2 operates on individual frames)
        frames_time = tf.signal.irfft(masked_complex, fft_length=[FFT_LEN])
        frames_time = frames_time[..., :FRAME_LEN]  # (batch, n_frames, 256)

        refined_frames = self.stage2(frames_time)  # (batch, n_frames, 256)

        # overlap-add the refined frames back into continuous audio
        output_audio = tf.signal.overlap_and_add(
            refined_frames, frame_step=HOP_LEN
        )  # (batch, n_samples_out)

        return output_audio


if __name__ == "__main__":
    import soundfile as sf
    import numpy as np

    clean, sr = sf.read("data/pairs/clean_aligned.wav")
    decoded, _ = sf.read("data/pairs/decoded_aligned.wav")

    clean_t = tf.constant(clean[np.newaxis, :], dtype=tf.float32)
    decoded_t = tf.constant(decoded[np.newaxis, :], dtype=tf.float32)

    model = DTLNModel()
    output = model(decoded_t)

    print(f"Input shape:  {decoded_t.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Length match: {output.shape[-1] == decoded_t.shape[-1]}")