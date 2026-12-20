from unittest.mock import patch

import pytest
import torch
from rotary_embedding_torch import RotaryEmbedding
from rotary_embedding_torch.rotary_embedding_torch import rotate_half

from audio_separator.separator.uvr_lib_v5 import device_utils
from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as bs_mod
from audio_separator.separator.uvr_lib_v5.roformer import mel_band_roformer as mel_mod
from audio_separator.separator.uvr_lib_v5.roformer import rotary as rotary_mod


def _float32_reference(rotary: RotaryEmbedding, tensor: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(tensor.shape[-2], device=tensor.device, dtype=torch.float32)
    angles = torch.einsum("n, f -> n f", positions, rotary.freqs.float())
    angles = torch.repeat_interleave(angles, 2, dim=-1)
    rotated = tensor.float() * angles.cos() + rotate_half(tensor.float()) * angles.sin()
    return rotated.to(tensor.dtype)


def _seed_low_precision_cache(rotary: RotaryEmbedding, *, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
    rotary.cached_freqs = torch.zeros(seq_len, rotary.freqs.numel() * 2, device=device, dtype=dtype)


HALF_UNIT_ROUNDOFF = 2.0**-11
HALF_ROTATION_TABLES = rotary_mod._HALF_ROTATION_TABLES_ATTR


def _exact_rotation(rotary: RotaryEmbedding, tensor: torch.Tensor, *, seq_dim: int = -2) -> torch.Tensor:
    """Rotate in float64 using the same float32 angles the helper builds."""
    positions = torch.arange(tensor.shape[seq_dim], dtype=torch.float32)
    angles = torch.einsum("n, f -> n f", positions, rotary.freqs.detach().float().cpu())
    angles = torch.repeat_interleave(angles, 2, dim=-1).double()
    if seq_dim == -3:
        angles = angles[:, None, :]
    values = tensor.detach().cpu().double()
    return values * angles.cos() + rotate_half(values) * angles.sin()


def _half_rotation_error(actual: torch.Tensor, rotary: RotaryEmbedding, tensor: torch.Tensor, *, seq_dim: int = -2) -> torch.Tensor:
    """Return each element's error as a multiple of its float16 rotation bound.

    Rounding the cos/sin tables, the two products and their sum each cost at
    most one unit roundoff, so a rotated pair stays within three unit
    roundoffs of the pair's norm. A tiny absolute term covers subnormals.
    """
    pairs = tensor.detach().cpu().double().unflatten(-1, (-1, 2))
    norms = pairs.square().sum(dim=-1, keepdim=True).sqrt().expand_as(pairs).flatten(-2)
    bound = 3 * HALF_UNIT_ROUNDOFF * norms + 1e-6
    error = (actual.detach().cpu().double() - _exact_rotation(rotary, tensor, seq_dim=seq_dim)).abs()
    return error / bound


def test_mel_and_bs_use_the_shared_rotary_helper():
    assert mel_mod._rotate_queries_or_keys is rotary_mod.rotate_queries_or_keys
    assert bs_mod._rotate_queries_or_keys is rotary_mod.rotate_queries_or_keys


def test_cpu_autocast_replaces_low_precision_cache_and_preserves_input_dtype():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=64)
    tensor = torch.randn(2, 4, 1101, 64, dtype=torch.bfloat16)
    _seed_low_precision_cache(rotary, seq_len=1101, device=tensor.device, dtype=torch.bfloat16)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    expected = _float32_reference(rotary, tensor)
    assert actual.dtype == tensor.dtype
    assert rotary.cached_freqs.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    cached_freqs = rotary.cached_freqs
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        repeated = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert rotary.cached_freqs is cached_freqs
    torch.testing.assert_close(repeated, expected, rtol=0, atol=0)


def test_compiled_rotation_bypasses_mutable_frequency_cache():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=8)
    tensor = torch.randn(1, 2, 11, 8)
    cached_freqs = torch.zeros(11, 8)
    rotary.cached_freqs = cached_freqs

    with patch.object(torch.compiler, "is_compiling", return_value=True):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert rotary.cached_freqs is cached_freqs
    torch.testing.assert_close(actual, _float32_reference(rotary, tensor))


def test_rotation_does_not_open_autocast_for_an_unsupported_backend():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=8)
    tensor = torch.randn(1, 4, 8)

    with (
        patch.object(device_utils, "supports_autocast", return_value=False),
        patch.object(device_utils.torch, "autocast", side_effect=AssertionError("autocast must not be opened")),
    ):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert actual.shape == tensor.shape


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_mps_autocast_uses_float32_angles_and_replaces_low_precision_cache():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=64).to("mps")
    tensor = torch.randn(2, 4, 1101, 64, device="mps", dtype=torch.float16)
    _seed_low_precision_cache(rotary, seq_len=1101, device=tensor.device, dtype=torch.float16)

    with torch.autocast(device_type="mps", dtype=torch.float16):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    expected = _float32_reference(rotary, tensor)
    assert actual.dtype == tensor.dtype
    assert rotary.cached_freqs.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")),
    ],
)
def test_native_half_rotation_stays_in_float16_and_tracks_the_exact_rotation(device):
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=64).to(device)
    tensor = torch.randn(2, 4, 1101, 64).half().to(device)

    with patch.object(rotary_mod, "apply_rotary_emb", side_effect=AssertionError("the float32 helper must not be used")):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    angle_cache, cos, signed_sin = getattr(rotary, HALF_ROTATION_TABLES)
    assert actual.dtype == torch.float16
    assert actual.device == tensor.device
    assert angle_cache is rotary.cached_freqs
    assert angle_cache.dtype == torch.float32
    assert cos.dtype == signed_sin.dtype == torch.float16
    assert _half_rotation_error(actual, rotary, tensor).max().item() <= 1


def test_native_half_rotation_reuses_tables_until_the_angle_cache_changes():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=8)
    tensor = torch.randn(1, 2, 32, 8).half()

    first = rotary_mod.rotate_queries_or_keys(rotary, tensor)
    tables = getattr(rotary, HALF_ROTATION_TABLES)

    # A shorter sequence slices the stored tables instead of rebuilding them.
    shorter = rotary_mod.rotate_queries_or_keys(rotary, tensor[..., :17, :])
    assert getattr(rotary, HALF_ROTATION_TABLES) is tables
    assert torch.equal(shorter, first[..., :17, :])

    # A longer sequence replaces the float32 angle cache, which rebuilds the tables.
    longer_tensor = torch.randn(1, 2, 48, 8).half()
    longer = rotary_mod.rotate_queries_or_keys(rotary, longer_tensor)
    rebuilt = getattr(rotary, HALF_ROTATION_TABLES)
    assert rebuilt is not tables
    assert rebuilt[0] is rotary.cached_freqs
    assert rebuilt[1].shape[0] == 48
    assert _half_rotation_error(longer, rotary, longer_tensor).max().item() <= 1

    # Clearing the angle cache, as precision configuration does, rebuilds them too.
    rotary.cached_freqs = None
    repeated = rotary_mod.rotate_queries_or_keys(rotary, tensor)
    assert getattr(rotary, HALF_ROTATION_TABLES) is not rebuilt
    assert torch.equal(repeated, first)


def test_native_half_tables_follow_restored_float32_frequencies():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=64)
    float32_frequencies = rotary.freqs.detach().clone()
    tensor = torch.randn(1, 2, 1101, 64).half()

    # Module.half() rounds the base frequencies, so tables built now are too coarse.
    rotary.half()
    coarse = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    # Native float16 setup restores the float32 frequencies and clears the angle cache.
    rotary.freqs.data = float32_frequencies
    rotary.cached_freqs = None
    restored = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert _half_rotation_error(coarse, rotary, tensor).max().item() > 1
    assert _half_rotation_error(restored, rotary, tensor).max().item() <= 1


def test_native_half_rotation_supports_sequence_before_heads():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=8, seq_before_head_dim=True)
    tensor = torch.randn(2, 37, 4, 8).half()

    actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert actual.dtype == torch.float16
    assert hasattr(rotary, HALF_ROTATION_TABLES)
    assert _half_rotation_error(actual, rotary, tensor, seq_dim=-3).max().item() <= 1


def test_autocast_keeps_the_float32_rotation_for_float16_tensors():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=64)
    tensor = torch.randn(2, 4, 1101, 64).half()

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert actual.dtype == torch.float16
    assert not hasattr(rotary, HALF_ROTATION_TABLES)
    torch.testing.assert_close(actual, _float32_reference(rotary, tensor), rtol=0, atol=0)


def test_directml_keeps_its_float32_rotation_for_float16_tensors():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=64)
    tensor = torch.randn(2, 4, 1101, 64).half()

    with patch.object(rotary_mod, "_is_dml_device", return_value=True):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert actual.dtype == torch.float16
    assert not hasattr(rotary, HALF_ROTATION_TABLES)
    torch.testing.assert_close(actual, _float32_reference(rotary, tensor), rtol=0, atol=0)


def test_partial_head_rotation_stays_with_the_float32_helper():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=4)
    tensor = torch.randn(1, 2, 11, 8).half()

    actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert actual.dtype == torch.float16
    assert not hasattr(rotary, HALF_ROTATION_TABLES)
    torch.testing.assert_close(actual[..., :4], _float32_reference(rotary, tensor[..., :4]), rtol=0, atol=0)
    assert torch.equal(actual[..., 4:], tensor[..., 4:])


def test_compiled_native_half_rotation_bypasses_mutable_caches():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(dim=8)
    tensor = torch.randn(1, 2, 11, 8).half()
    cached_freqs = torch.zeros(11, 8)
    rotary.cached_freqs = cached_freqs

    with patch.object(torch.compiler, "is_compiling", return_value=True):
        actual = rotary_mod.rotate_queries_or_keys(rotary, tensor)

    assert rotary.cached_freqs is cached_freqs
    assert not hasattr(rotary, HALF_ROTATION_TABLES)
    assert actual.dtype == torch.float16
    assert _half_rotation_error(actual, rotary, tensor).max().item() <= 1
