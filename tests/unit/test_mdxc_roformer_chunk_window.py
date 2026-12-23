import pytest
import torch

from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator, _roformer_chunk_window


def _overlap_add(chunk_values, total, chunk_size, step):
    """Weighted overlap-add of constant chunks, normalised like demix()."""
    window = _roformer_chunk_window(chunk_size)
    result, counter = torch.zeros(total), torch.zeros(total)
    starts = MDXCSeparator._roformer_chunk_starts(total, chunk_size, step)
    for value, start in zip(chunk_values, starts, strict=True):
        length = min(chunk_size, total - start)
        result[start : start + length] += value * window[:length]
        counter[start : start + length] += window[:length]
    return result / counter.clamp(min=1e-10)


@pytest.mark.parametrize("overlap", [2, 4])
def test_disagreeing_chunks_join_without_a_step(overlap):
    chunk_size, total = 4000, 12000
    step = chunk_size // overlap
    count = len(MDXCSeparator._roformer_chunk_starts(total, chunk_size, step))
    output = _overlap_add([float(i % 2) for i in range(count)], total, chunk_size, step)

    # A Hamming window jumps by about 0.07 here at overlap 2.
    assert output.diff().abs().max() < 0.005


def test_track_edges_keep_full_level():
    output = _overlap_add([1.0] * 5, 12000, 4000, 2000)
    assert torch.allclose(output, torch.ones_like(output), atol=1e-4)
