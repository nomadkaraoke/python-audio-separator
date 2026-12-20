import torch
from rotary_embedding_torch.rotary_embedding_torch import apply_rotary_emb, rotate_half

from audio_separator.separator.uvr_lib_v5.device_utils import autocast_disabled, autocast_enabled

# Attribute that keeps native float16 rotation tables on a RotaryEmbedding.
# It is a plain attribute rather than a buffer so that Module.half(), .float()
# and .to() never convert already-rounded tables in place. The tables are
# invalidated through the float32 angle cache they were built from instead.
_HALF_ROTATION_TABLES_ATTR = "_audio_separator_half_rotation_tables"


def _is_dml_device(device: torch.device) -> bool:
    """Return whether a device uses torch-directml's private backend slot."""
    return device.type == "privateuseone"


def _can_cache_on_embedding(rotary_embed) -> bool:
    """Return whether rotary state may be stored on the embedding between calls."""
    # A compiled graph is shared by many regional Transformer instances. Their
    # time and frequency embeddings have different cache shapes, so reading or
    # mutating cached_freqs here creates instance-state guards and repeated
    # Dynamo recompilations. Angle construction is cheap relative to attention
    # and becomes part of the compiled graph, so skip the mutable cache while
    # Dynamo is tracing.
    is_compiling = torch.compiler.is_compiling()
    return (
        not is_compiling
        and rotary_embed.cache_if_possible
        and not rotary_embed.learned_freq
        and rotary_embed.freqs_for != "pixel"
    )


def _float32_frequencies(rotary_embed, *, seq_len: int, device: torch.device) -> torch.Tensor:
    """Build or retrieve rotary angles without allowing autocast to reduce precision."""
    should_cache = _can_cache_on_embedding(rotary_embed)
    cached_freqs = rotary_embed.cached_freqs if should_cache else None

    if (
        should_cache
        and cached_freqs is not None
        and cached_freqs.dtype == torch.float32
        and cached_freqs.device == device
        and seq_len <= cached_freqs.shape[0]
    ):
        return cached_freqs[:seq_len].detach()

    positions = rotary_embed.get_seq_pos(seq_len, device=device, dtype=torch.float32)
    base_frequencies = rotary_embed.freqs.to(dtype=torch.float32)
    frequencies = torch.einsum("..., f -> ... f", positions, base_frequencies)
    frequencies = torch.repeat_interleave(frequencies, 2, dim=-1)

    if should_cache:
        # Replace an older low-precision cache instead of allowing it to be
        # reused after leaving an autocast region.
        rotary_embed.cached_freqs = frequencies.detach()

    return frequencies


def _uses_native_half_rotation(rotary_embed, tensor: torch.Tensor) -> bool:
    """Return whether a tensor is rotated in float16 instead of through float32.

    Only native float16 inference takes this path. Autocast keeps the float32
    rotation so its results stay bit-identical, DirectML keeps its dedicated
    branch, and partial-head rotations stay with rotary-embedding-torch.
    """
    return (
        tensor.dtype == torch.float16
        and tensor.shape[-1] == 2 * rotary_embed.freqs.shape[-1]
        and not _is_dml_device(tensor.device)
        and not autocast_enabled(tensor.device)
    )


def _native_half_rotation_tables(rotary_embed, *, seq_len: int, device: torch.device, dtype: torch.dtype):
    """Return cos and signed sin tables in the tensor dtype, built from float32 angles.

    The angles (position x frequency) need float32, but their cos and sin lie
    in [-1, 1] and can be rounded to float16 once. The sin table carries the
    sign of the pair rotation, (-sin, +sin), so applying it needs no negation.

    The tables are stored on the embedding and stay valid for as long as the
    float32 angle cache they were derived from is the embedding's current one.
    Anything that rebuilds or clears cached_freqs (a longer sequence, a device
    or precision change, restored frequencies) therefore rebuilds them too.
    """
    frequencies = _float32_frequencies(rotary_embed, seq_len=seq_len, device=device)

    # _float32_frequencies has just validated or replaced cached_freqs, so when
    # caching is allowed it holds float32 angles for at least seq_len positions.
    angle_cache = rotary_embed.cached_freqs if _can_cache_on_embedding(rotary_embed) else None

    if angle_cache is not None:
        stored = getattr(rotary_embed, _HALF_ROTATION_TABLES_ATTR, None)
        if stored is not None and stored[0] is angle_cache and stored[1].dtype == dtype:
            return stored[1][:seq_len], stored[2][:seq_len]
        frequencies = angle_cache

    cos = frequencies.cos().to(dtype=dtype)
    sin_pairs = frequencies.sin().unflatten(-1, (-1, 2))
    signed_sin = torch.stack((-sin_pairs[..., 0], sin_pairs[..., 1]), dim=-1).flatten(-2).to(dtype=dtype)

    if angle_cache is not None:
        setattr(rotary_embed, _HALF_ROTATION_TABLES_ATTR, (angle_cache, cos.detach(), signed_sin.detach()))
        return cos[:seq_len], signed_sin[:seq_len]

    return cos, signed_sin


def _rotate_with_tables(tensor: torch.Tensor, cos: torch.Tensor, signed_sin: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved feature pairs without leaving the tensor dtype.

    For each pair (x1, x2) this computes (x1 cos - x2 sin, x2 cos + x1 sin),
    the same rotation as tensor * cos + rotate_half(tensor) * sin.
    """
    first, second = tensor.unflatten(-1, (-1, 2)).unbind(dim=-1)
    swapped = torch.stack((second, first), dim=-1).flatten(-2)
    return tensor * cos + swapped * signed_sin


def rotate_queries_or_keys(rotary_embed, tensor: torch.Tensor) -> torch.Tensor:
    """Apply full-head rotary embeddings with float32 angles on every backend.

    rotary-embedding-torch 0.6.5 disables CUDA autocast only, so CPU and MPS
    autocast can otherwise lower the precision of its position/angle einsum.
    DirectML also rejects the empty edge tensors concatenated by the upstream
    helper when the full head dimension is rotated, so that case keeps the
    existing concat-free implementation.

    Native float16 tensors are rotated in float16. The upstream helper would
    promote every query and key to float32, recompute cos/sin on each call and
    cast the result back; issue #314 measured that round trip at 30-46% of
    attention time on MPS. The angles are still built in float32; only their
    cos/sin tables, computed once per embedding, and the rotation itself use
    float16.

    This module reads rotary-embedding-torch internals (freqs, cached_freqs,
    cache_if_possible, learned_freq, freqs_for, default_seq_dim, get_seq_pos)
    rather than a public API, which is why pyproject pins the dependency to
    the 0.6.x series these helpers are validated against.
    """
    input_dtype = tensor.dtype
    seq_dim = rotary_embed.default_seq_dim
    seq_len = tensor.shape[seq_dim]

    if _uses_native_half_rotation(rotary_embed, tensor):
        cos, signed_sin = _native_half_rotation_tables(rotary_embed, seq_len=seq_len, device=tensor.device, dtype=input_dtype)

        if seq_dim == -3:
            cos, signed_sin = cos[:, None, :], signed_sin[:, None, :]

        return _rotate_with_tables(tensor, cos, signed_sin)

    with autocast_disabled(tensor.device):
        frequencies = _float32_frequencies(rotary_embed, seq_len=seq_len, device=tensor.device)

        if seq_dim == -3:
            frequencies = frequencies[:, None, :]

        if _is_dml_device(tensor.device) and frequencies.shape[-1] == tensor.shape[-1]:
            rotated = tensor * frequencies.cos() + rotate_half(tensor) * frequencies.sin()
        else:
            rotated = apply_rotary_emb(frequencies, tensor, seq_dim=seq_dim)

    return rotated.to(dtype=input_dtype)
