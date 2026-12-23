import pytest
import numpy as np
import logging
from audio_separator.separator.ensembler import Ensembler

@pytest.fixture
def logger():
    return logging.getLogger("test")

def test_ensembler_avg_wave(logger):
    # Test simple averaging
    wav1 = np.ones((2, 100))
    wav2 = np.zeros((2, 100))
    ensembler = Ensembler(logger, algorithm="avg_wave")
    result = ensembler.ensemble([wav1, wav2])
    assert np.allclose(result, 0.5)

def test_ensembler_weighted_avg(logger):
    # Test weighted averaging
    wav1 = np.ones((2, 100))
    wav2 = np.zeros((2, 100))
    ensembler = Ensembler(logger, algorithm="avg_wave", weights=[3.0, 1.0])
    result = ensembler.ensemble([wav1, wav2])
    assert np.allclose(result, 0.75)

def test_ensembler_different_lengths(logger):
    # Test padding for different lengths
    wav1 = np.ones((2, 100))
    wav2 = np.zeros((2, 80))
    ensembler = Ensembler(logger, algorithm="avg_wave")
    result = ensembler.ensemble([wav1, wav2])
    assert result.shape == (2, 100)
    assert np.allclose(result[:, :80], 0.5)
    assert np.allclose(result[:, 80:], 0.5) # 0.5 * 1 + 0.5 * 0

def test_ensembler_median_wave(logger):
    wav1 = np.ones((2, 100))
    wav2 = np.zeros((2, 100))
    wav3 = np.ones((2, 100)) * 0.7
    ensembler = Ensembler(logger, algorithm="median_wave")
    result = ensembler.ensemble([wav1, wav2, wav3])
    assert np.allclose(result, 0.7)

def test_ensembler_max_wave(logger):
    wav1 = np.array([[1.0, -2.0], [3.0, -4.0]])
    wav2 = np.array([[0.5, -1.0], [4.0, -3.0]])
    ensembler = Ensembler(logger, algorithm="max_wave")
    result = ensembler.ensemble([wav1, wav2])
    # key=np.abs, so max of (1.0, 0.5) is 1.0, (-2.0, -1.0) is -2.0, (3.0, 4.0) is 4.0, (-4.0, -3.0) is -4.0
    expected = np.array([[1.0, -2.0], [4.0, -4.0]])
    assert np.allclose(result, expected)

def test_ensembler_min_wave(logger):
    wav1 = np.array([[1.0, -2.0], [3.0, -4.0]])
    wav2 = np.array([[0.5, -1.0], [4.0, -3.0]])
    ensembler = Ensembler(logger, algorithm="min_wave")
    result = ensembler.ensemble([wav1, wav2])
    # key=np.abs, so min of (1.0, 0.5) is 0.5, (-2.0, -1.0) is -1.0, (3.0, 4.0) is 3.0, (-4.0, -3.0) is -3.0
    expected = np.array([[0.5, -1.0], [3.0, -3.0]])
    assert np.allclose(result, expected)

def test_ensembler_avg_fft(logger):
    # FFT algorithms involve STFT/ISTFT which are harder to test with simple constants
    # but we can check if it returns a valid waveform of correct shape
    wav1 = np.random.rand(2, 1024)
    wav2 = np.random.rand(2, 1024)
    ensembler = Ensembler(logger, algorithm="avg_fft")
    result = ensembler.ensemble([wav1, wav2])
    assert result.shape == (2, 1024)

def test_ensembler_ensemble_wav_uvr(logger):
    # Linear Ensemble (least noisy chunk)
    wav1 = np.ones((2, 1000))
    wav2 = np.zeros((2, 1000))
    ensembler = Ensembler(logger, algorithm="ensemble_wav")
    # It splits into 240 chunks by default. Each chunk in wav2 is less noisy (all 0s)
    # so the result should be all 0s.
    result = ensembler.ensemble([wav1, wav2])
    assert np.allclose(result, 0.0)

def test_ensembler_empty_list(logger):
    ensembler = Ensembler(logger)
    assert ensembler.ensemble([]) is None

def test_ensembler_single_waveform(logger):
    wav = np.random.rand(2, 100)
    ensembler = Ensembler(logger)
    result = ensembler.ensemble([wav])
    assert np.array_equal(result, wav)

def test_ensembler_mismatched_channels(logger):
    wav1 = np.random.rand(2, 100)
    wav2 = np.random.rand(1, 100)
    ensembler = Ensembler(logger)
    # Broadcasing will happen in np.zeros_like(waveforms[0]) + w * weight
    # but let's see what happens. Actually it should probably be handled or at least tested.
    # Current implementation pads length but not channels.
    with pytest.raises(ValueError):
        ensembler.ensemble([wav1, wav2])

def test_ensembler_mono_stft(logger):
    wav_mono = np.random.rand(1024)
    ensembler = Ensembler(logger)
    spec = ensembler._stft(wav_mono)
    assert spec.shape[0] == 2 # Should be converted to stereo

def test_ensembler_single_channel_stft(logger):
    wav_mono = np.random.rand(1, 1024)
    ensembler = Ensembler(logger)
    spec = ensembler._stft(wav_mono)
    assert spec.shape[0] == 2 # Should be converted to stereo

def test_ensembler_median_fft(logger):
    wav1 = np.random.rand(2, 1024)
    wav2 = np.random.rand(2, 1024)
    wav3 = np.random.rand(2, 1024)
    ensembler = Ensembler(logger, algorithm="median_fft")
    result = ensembler.ensemble([wav1, wav2, wav3])
    assert result.shape == (2, 1024)
    assert np.all(np.isfinite(result))

def test_ensembler_min_fft(logger):
    wav1 = np.random.rand(2, 1024)
    wav2 = np.random.rand(2, 1024)
    ensembler = Ensembler(logger, algorithm="min_fft")
    result = ensembler.ensemble([wav1, wav2])
    assert result.shape == (2, 1024)
    assert np.all(np.isfinite(result))

def test_ensembler_max_fft(logger):
    wav1 = np.random.rand(2, 1024)
    wav2 = np.random.rand(2, 1024)
    ensembler = Ensembler(logger, algorithm="max_fft")
    result = ensembler.ensemble([wav1, wav2])
    assert result.shape == (2, 1024)
    assert np.all(np.isfinite(result))

def test_ensembler_uvr_max_spec(logger):
    wav1 = np.random.rand(2, 4096).astype(np.float32)
    wav2 = np.random.rand(2, 4096).astype(np.float32)
    ensembler = Ensembler(logger, algorithm="uvr_max_spec")
    result = ensembler.ensemble([wav1, wav2])
    assert result.ndim == 2
    assert np.all(np.isfinite(result))

def test_ensembler_uvr_min_spec(logger):
    wav1 = np.random.rand(2, 4096).astype(np.float32)
    wav2 = np.random.rand(2, 4096).astype(np.float32)
    ensembler = Ensembler(logger, algorithm="uvr_min_spec")
    result = ensembler.ensemble([wav1, wav2])
    assert result.ndim == 2
    assert np.all(np.isfinite(result))

def test_ensembler_invalid_algorithm(logger):
    wav1 = np.random.rand(2, 100)
    ensembler = Ensembler(logger, algorithm="nonexistent")
    with pytest.raises(ValueError, match="Unknown ensemble algorithm"):
        ensembler.ensemble([wav1, wav1])

def test_ensembler_weight_mismatch_fallback(logger):
    wav1 = np.ones((2, 100))
    wav2 = np.zeros((2, 100))
    # 3 weights for 2 waveforms should fall back to equal weights
    ensembler = Ensembler(logger, algorithm="avg_wave", weights=[1.0, 2.0, 3.0])
    result = ensembler.ensemble([wav1, wav2])
    assert np.allclose(result, 0.5)  # equal weights -> simple average


@pytest.mark.parametrize("algorithm", ["min_fft", "max_fft", "median_fft", "uvr_max_spec", "uvr_min_spec"])
def test_ensembler_stft_keeps_length_and_level(logger, algorithm):
    length = 1024 * 20 + 1016  # no multiple of the STFT hop
    rng = np.random.default_rng(0)
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(length) / 44100)
    waveforms = [np.tile(tone + 0.03 * rng.standard_normal(length), (2, 1)).astype(np.float32) for _ in range(3)]
    result = Ensembler(logger, algorithm=algorithm).ensemble(waveforms)
    assert result.shape == (2, length)
    assert np.abs(result).max() < 2 * np.abs(waveforms).max()


@pytest.mark.parametrize("algorithm", ["avg_fft", "min_fft", "max_fft", "median_fft", "uvr_max_spec", "uvr_min_spec"])
def test_ensembler_stft_returns_identical_inputs(logger, algorithm):
    length = 1024 * 20 + 1016  # no multiple of the STFT hop
    waveform = np.random.default_rng(0).uniform(-0.5, 0.5, (2, length)).astype(np.float32)
    result = Ensembler(logger, algorithm=algorithm).ensemble([waveform] * 3)
    np.testing.assert_allclose(result, waveform, atol=1e-4)
