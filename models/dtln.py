import tensorflow as tf
from tensorflow.keras import layers, Model

FFT_BINS = 129   # from 256-pt rFFT
FRAME_LEN = 256
LSTM_UNITS = 64


class DTLNStage1(Model):
    """Stage 1: operates on STFT magnitude, predicts a multiplicative mask."""
    def __init__(self, units=LSTM_UNITS, freq_bins=FFT_BINS):
        super().__init__()
        self.lstm1 = layers.LSTM(units, return_sequences=True, name="stage1_lstm1")
        self.lstm2 = layers.LSTM(units, return_sequences=True, name="stage1_lstm2")
        self.mask_dense = layers.Dense(freq_bins, activation="sigmoid", name="stage1_mask")

    def call(self, mag_input):
        x = self.lstm1(mag_input)
        x = self.lstm2(x)
        mask = self.mask_dense(x)
        return mask


class DTLNStage2(Model):
    """Stage 2: operates on the time-domain frame after stage-1 masking + iSTFT,
    refines directly in the time domain (learned filter)."""
    def __init__(self, units=LSTM_UNITS, frame_len=FRAME_LEN):
        super().__init__()
        self.lstm1 = layers.LSTM(units, return_sequences=True, name="stage2_lstm1")
        self.lstm2 = layers.LSTM(units, return_sequences=True, name="stage2_lstm2")
        self.refine_dense = layers.Dense(frame_len, activation="tanh", name="stage2_refine")

    def call(self, time_input):
        x = self.lstm1(time_input)
        x = self.lstm2(x)
        refined = self.refine_dense(x)
        return refined


if __name__ == "__main__":
    stage1 = DTLNStage1()
    stage2 = DTLNStage2()

    dummy_mag = tf.random.normal((1, 100, FFT_BINS))     # (batch, n_frames, freq_bins)
    dummy_time = tf.random.normal((1, 100, FRAME_LEN))    # (batch, n_frames, frame_len)

    mask_out = stage1(dummy_mag)
    refine_out = stage2(dummy_time)

    print(f"Stage 1 output shape: {mask_out.shape} (expected: (1, 100, {FFT_BINS}))")
    print(f"Stage 2 output shape: {refine_out.shape} (expected: (1, 100, {FRAME_LEN}))")

    stage1.summary()
    stage2.summary()

    total_params = stage1.count_params() + stage2.count_params()
    print(f"\nTotal parameters (stage1 + stage2): {total_params:,}")
    print(f"Target range: 150,000 - 250,000")