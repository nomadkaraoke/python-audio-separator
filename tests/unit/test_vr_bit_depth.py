import logging
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from audio_separator.separator.architectures.vr_separator import VRSeparator
from audio_separator.separator.common_separator import CommonSeparator


@pytest.mark.parametrize(
    "input_subtype, output_format, use_soundfile, output_subtype",
    [
        ("PCM_16", "WAV", False, "PCM_16"),
        ("PCM_24", "WAV", False, "PCM_24"),
        ("PCM_32", "WAV", False, "PCM_32"),
        ("FLOAT", "WAV", False, "PCM_32"),
        ("DOUBLE", "WAV", False, "PCM_32"),
        ("FLOAT", "WAV", True, "PCM_32"),
        # FLAC has no PCM_32
        ("PCM_32", "FLAC", True, "PCM_24"),
        ("FLOAT", "FLAC", True, "PCM_24"),
        ("DOUBLE", "FLAC", True, "PCM_24"),
        # PAF has no PCM_32 and VOC has no PCM_24 either
        ("FLOAT", "PAF", True, "PCM_24"),
        ("FLOAT", "VOC", True, "PCM_16"),
    ],
)
def test_vr_output_keeps_input_bit_depth(tmp_path, monkeypatch, input_subtype, output_format, use_soundfile, output_subtype):
    monkeypatch.chdir(tmp_path)
    audio = 0.5 * np.random.default_rng(0).uniform(-1, 1, (4410, 2))
    sf.write("input.wav", audio, 44100, subtype=input_subtype)
    (tmp_path / "model.pth").write_bytes(b"0" * 1024)

    separator = VRSeparator.__new__(VRSeparator)
    config = {"logger": logging.getLogger(__name__), "model_data": {}, "model_name": "model", "model_path": "model.pth"}
    config.update(
        output_format=output_format,
        use_soundfile=use_soundfile,
        sample_rate=44100,
        normalization_threshold=0.9,
        amplification_threshold=0.0,
    )
    config.update(torch_device=None, output_single_stem=None)
    CommonSeparator.__init__(separator, config)
    separator.model_samplerate = 44100
    separator.aggressiveness = {}

    # Replace the model inference; the bit depth detection and the file writing run for real
    with (
        patch.object(separator, "_ensure_model_loaded"),
        patch.object(separator, "loading_mix"),
        patch.object(separator, "inference_vr", return_value=(np.zeros(1), np.zeros(1))),
        patch.object(separator, "spec_to_wav", return_value=audio.T.copy()),
    ):
        outputs = separator.separate("input.wav")

    assert [sf.info(output).subtype for output in outputs] == [output_subtype] * 2
