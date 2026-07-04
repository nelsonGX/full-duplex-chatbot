import numpy as np

from src.turn import _SmartTurn, _log_mel_spectrogram


class FakeSession:
    def __init__(self):
        self.seen = None

    def run(self, _outputs, inputs):
        self.seen = inputs["input_features"]
        return [np.array([[0.25]], dtype=np.float32)]


def test_log_mel_spectrogram_matches_smart_turn_shape():
    audio = np.zeros(16_000, dtype=np.float32)

    features = _log_mel_spectrogram(audio, n_mels=80, n_frames=800)

    assert features.shape == (80, 800)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_smart_turn_predict_sends_rank_three_features():
    model = _SmartTurn.__new__(_SmartTurn)
    model.sess = FakeSession()
    model._in = "input_features"
    model._input_shape = ["batch_size", 80, 800]

    confidence = model.predict(np.zeros(16_000, dtype=np.float32))

    assert confidence == 0.25
    assert model.sess.seen.shape == (1, 80, 800)
    assert model.sess.seen.dtype == np.float32
