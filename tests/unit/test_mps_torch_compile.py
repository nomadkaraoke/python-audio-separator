from unittest.mock import Mock, patch

from packaging import version
import pytest
import torch

from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import Transformer as BSTransformer
from audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer import Transformer as MelBandTransformer
from audio_separator.separator.uvr_lib_v5.roformer import rotary as rotary_module
from rotary_embedding_torch import RotaryEmbedding


@pytest.fixture(autouse=True)
def _forget_static_compile_shapes():
    """The record of static shapes is shared by every separator in the process."""
    with patch.dict(MDXCSeparator._static_compile_shapes, clear=True):
        yield


def _separator(*, use_torch_compile=True, policy_allows_compile=True):
    separator = object.__new__(MDXCSeparator)
    separator.logger = Mock()
    separator.use_torch_compile = use_torch_compile
    separator._should_torch_compile = use_torch_compile and policy_allows_compile
    separator.effective_torch_compile = False
    separator.torch_device = torch.device("mps")
    separator.model_path = "model.ckpt"
    separator.roformer_model_type = "mel_band_roformer"
    separator.effective_precision = "fp32"
    separator.model_run = Mock()
    separator.model_run.layers = torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])])
    return separator


@pytest.mark.parametrize(
    "transformer",
    [
        MelBandTransformer(dim=16, depth=1, dim_head=4, heads=2, rotary_embed=RotaryEmbedding(dim=4), flash_attn=True),
        BSTransformer(dim=16, depth=1, dim_head=4, heads=2, rotary_embed=RotaryEmbedding(dim=4), flash_attn=True),
        BSTransformer(dim=16, depth=1, dim_head=4, heads=2, flash_attn=True, linear_attn=True),
    ],
    ids=["mel-band", "bs-rotary", "bs-linear"],
)
def test_regional_transformer_is_captured_as_one_dynamo_graph(transformer):
    if version.parse(torch.__version__.split("+")[0]) < version.parse("2.6"):
        pytest.skip("Regional compilation requires PyTorch 2.6 or newer")

    explanation = torch._dynamo.explain(transformer.eval())(torch.randn(2, 8, 16))

    assert explanation.graph_count == 1
    assert explanation.graph_break_count == 0


@pytest.mark.parametrize("transformer_class", [MelBandTransformer, BSTransformer], ids=["mel-band", "bs-rotary"])
def test_native_half_regional_transformer_is_captured_as_one_dynamo_graph(transformer_class):
    if version.parse(torch.__version__.split("+")[0]) < version.parse("2.6"):
        pytest.skip("Regional compilation requires PyTorch 2.6 or newer")

    rotary = RotaryEmbedding(dim=4)
    transformer = transformer_class(dim=16, depth=1, dim_head=4, heads=2, rotary_embed=rotary, flash_attn=True).eval()
    float32_frequencies = rotary.freqs.detach().clone()
    transformer.half()
    rotary.freqs.data = float32_frequencies

    explanation = torch._dynamo.explain(transformer)(torch.randn(2, 8, 16).half())

    assert explanation.graph_count == 1
    assert explanation.graph_break_count == 0
    # Tracing builds the float16 rotation tables inside the graph instead of on the embedding.
    assert rotary.cached_freqs is None
    assert not hasattr(rotary, rotary_module._HALF_ROTATION_TABLES_ATTR)


def _tiny_transformer(transformer_class, *, half=False, **kwargs):
    rotary = RotaryEmbedding(dim=4)
    transformer = transformer_class(dim=16, depth=2, dim_head=4, heads=2, rotary_embed=rotary, flash_attn=True, **kwargs).eval()
    if half:
        float32_frequencies = rotary.freqs.detach().clone()
        transformer.half()
        rotary.freqs.data = float32_frequencies
    return transformer


def _separator_for(transformers, device_type):
    separator = _separator()
    separator.torch_device = torch.device(device_type)
    separator.model_run = torch.nn.Module()
    separator.model_run.layers = torch.nn.ModuleList([torch.nn.ModuleList(transformers)])
    return separator


@pytest.mark.parametrize("transformer_class", [MelBandTransformer, BSTransformer], ids=["mel-band", "bs"])
def test_mps_compiles_only_the_work_between_linear_and_attention_calls(transformer_class):
    transformer = _tiny_transformer(transformer_class, norm_output=True)

    targets = _separator_for([transformer], "mps")._regional_compile_targets()

    expected = [transformer.norm]
    for attention, feed_forward in transformer.layers:
        expected += [attention.norm, attention.split_heads, attention.merge_heads, feed_forward.net[0]]
    assert {id(target) for target in targets} == {id(module) for module in expected}
    assert len(targets) == len(expected)
    # torch.compile rewrites Linear as addmm, which is several times slower than nn.Linear on MPS.
    compiled_modules = [module for target in targets for module in target.modules()]
    assert not any(isinstance(module, torch.nn.Linear) for module in compiled_modules)


def test_mps_does_not_compile_an_identity_output_norm():
    transformer = _tiny_transformer(MelBandTransformer, norm_output=False)

    targets = _separator_for([transformer], "mps")._regional_compile_targets()

    assert len(targets) == 8
    assert not any(isinstance(target, torch.nn.Identity) for target in targets)


@pytest.mark.parametrize("device_type", ["cuda", "cpu"])
@pytest.mark.parametrize("transformer_class", [MelBandTransformer, BSTransformer], ids=["mel-band", "bs"])
def test_other_devices_compile_whole_transformer_blocks(transformer_class, device_type):
    transformer = _tiny_transformer(transformer_class)

    assert _separator_for([transformer], device_type)._regional_compile_targets() == [transformer]


def test_mps_compiles_linear_attention_blocks_whole():
    linear_block = BSTransformer(dim=16, depth=1, dim_head=4, heads=2, flash_attn=True, linear_attn=True)
    attention_block = _tiny_transformer(BSTransformer, norm_output=False)

    targets = _separator_for([linear_block, attention_block], "mps")._regional_compile_targets()

    assert targets[0] is linear_block
    assert len(targets) == 1 + 8


@pytest.mark.parametrize("half", [False, True], ids=["fp32", "native-fp16"])
@pytest.mark.parametrize("transformer_class", [MelBandTransformer, BSTransformer], ids=["mel-band", "bs"])
def test_mps_compile_targets_are_each_captured_as_one_dynamo_graph(transformer_class, half):
    if version.parse(torch.__version__.split("+")[0]) < version.parse("2.6"):
        pytest.skip("Regional compilation requires PyTorch 2.6 or newer")

    transformer = _tiny_transformer(transformer_class, half=half)
    attention, feed_forward = transformer.layers[0]
    dtype = torch.float16 if half else torch.float32
    x, qkv = torch.randn(2, 8, 16, dtype=dtype), torch.randn(2, 8, 24, dtype=dtype)
    out, gates = torch.randn(2, 2, 8, 4, dtype=dtype), torch.randn(2, 8, 2, dtype=dtype)

    for module, inputs in (
        (attention.norm, (x,)),
        (attention.split_heads, (qkv, attention.rotary_embed)),
        (attention.merge_heads, (out, gates)),
        (feed_forward.net[0], (x,)),
    ):
        explanation = torch._dynamo.explain(module)(*inputs)
        assert explanation.graph_count == 1
        assert explanation.graph_break_count == 0


@pytest.mark.parametrize("transformer_class", [MelBandTransformer, BSTransformer], ids=["mel-band", "bs"])
def test_head_modules_do_not_change_checkpoint_keys(transformer_class):
    attention = _tiny_transformer(transformer_class).layers[0][0]

    assert set(attention.state_dict()) == {
        "rotary_embed.freqs",
        "norm.gamma",
        "to_qkv.weight",
        "to_gates.weight",
        "to_gates.bias",
        "to_out.0.weight",
    }


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
@pytest.mark.parametrize("precision", ["fp32", "autocast", "native-fp16"])
@pytest.mark.parametrize("transformer_class", [MelBandTransformer, BSTransformer], ids=["mel-band", "bs"])
def test_mps_compiled_output_matches_eager_for_both_axes(transformer_class, precision):
    torch.manual_seed(0)
    half = precision == "native-fp16"
    # RoFormer runs time and frequency blocks with different shapes and shares the compiled code between them.
    transformers = [_tiny_transformer(transformer_class, half=half).to("mps") for _ in range(2)]
    dtype = torch.float16 if half else torch.float32
    inputs = [torch.randn(shape, device="mps", dtype=dtype) for shape in ((3, 24, 16), (24, 3, 16))]
    separator = _separator_for(transformers, "mps")

    def run():
        with torch.no_grad(), torch.autocast("mps", enabled=precision == "autocast"):
            return [transformer(x) for transformer, x in zip(transformers, inputs, strict=True)]

    eager = run()
    separator._configure_model_compilation()
    compiled = run()

    assert separator.effective_torch_compile is True
    separator.logger.warning.assert_not_called()
    for actual, expected in zip(compiled, eager, strict=True):
        assert actual.dtype == expected.dtype
        tolerance = {"fp32": 1e-5}.get(precision, 1e-2)
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def _run_chunk(separator, length):
    separator.model_run.side_effect = lambda part: part
    return separator._run_roformer_model(torch.zeros(2, length))


def _compile_options(compile_module):
    return [call.kwargs for call in compile_module.call_args_list]


def test_mps_compiles_for_static_shapes():
    separator = _separator()

    with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
        separator._configure_model_compilation()
        _run_chunk(separator, 100)
        _run_chunk(separator, 100)

    assert _compile_options(compile_module) == [{"dynamic": False}] * 2


@pytest.mark.parametrize("device_type", ["cuda", "cpu"])
def test_other_devices_keep_default_shape_handling(device_type):
    separator = _separator()
    separator.torch_device = torch.device(device_type)

    with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
        separator._configure_model_compilation()
        for length in (100, 200, 300, 400):
            _run_chunk(separator, length)

    assert _compile_options(compile_module) == [{}] * 2


def test_mps_switches_to_dynamic_shapes_before_exhausting_the_graph_limit():
    separator = _separator()

    with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
        separator._configure_model_compilation()
        for length in (100, 200, 100):
            _run_chunk(separator, length)
        assert _compile_options(compile_module) == [{"dynamic": False}] * 2

        for length in (300, 400, 100):
            _run_chunk(separator, length)

    # Recompiled once for shapes of any length, not once per new length.
    assert _compile_options(compile_module) == [{"dynamic": False}] * 2 + [{}] * 2
    assert separator.effective_torch_compile is True


def test_static_shapes_are_counted_across_separators_of_one_model_family():
    def options_for(model_path, family="mel_band_roformer", precision="fp32"):
        separator = _separator()
        separator.model_path, separator.roformer_model_type, separator.effective_precision = model_path, family, precision
        with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
            separator._configure_model_compilation()
            _run_chunk(separator, 100)
        return _compile_options(compile_module)[2:]

    assert options_for("a.ckpt") == []
    assert options_for("a.ckpt", precision="native_fp16") == []
    # Dynamo keeps graphs per function, so a third combination no longer fits.
    assert options_for("b.ckpt") == [{}] * 2
    # A known combination reuses its graphs, and the other family has its own functions.
    assert options_for("a.ckpt") == []
    assert options_for("b.ckpt", family="bs_roformer") == []


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_mps_compilation_survives_many_chunk_lengths():
    torch.manual_seed(0)
    # Graphs compiled by other tests count towards the same process-wide limit.
    torch._dynamo.reset()
    transformer = _tiny_transformer(MelBandTransformer, norm_output=False).to("mps")
    separator = _separator_for([transformer], "mps")
    features = {length: torch.randn(3, length, 16, device="mps") for length in range(20, 32)}
    separator.model_run.forward = lambda audio: transformer(features[audio.shape[-1]])[None]

    with torch.no_grad():
        eager = [transformer(x) for x in features.values()]
        separator._configure_model_compilation()
        with patch.object(torch._dynamo.config, "fail_on_recompile_limit_hit", True):
            compiled = [separator._run_roformer_model(torch.zeros(2, length)) for length in features]

    assert separator.effective_torch_compile is True
    separator.logger.warning.assert_not_called()
    for actual, expected in zip(compiled, eager, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_regional_compile_wraps_repeated_transformers():
    separator = _separator()

    with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
        separator._configure_model_compilation()

    assert separator.is_torch_compiled is True
    assert compile_module.call_count == 2
    separator.logger.warning.assert_not_called()


def test_regional_compile_skips_when_policy_does_not_enable_it():
    separator = _separator(policy_allows_compile=False)

    with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
        separator._configure_model_compilation()

    assert separator.is_torch_compiled is False
    assert separator.effective_torch_compile is False
    compile_module.assert_not_called()
    separator.logger.warning.assert_not_called()


def test_disabled_regional_compile_is_silent():
    separator = _separator(use_torch_compile=False)

    with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
        separator._configure_model_compilation()

    assert separator.is_torch_compiled is False
    compile_module.assert_not_called()
    separator.logger.warning.assert_not_called()


def test_regional_compile_requires_restorable_module_calls():
    separator = _separator()
    transformer = Mock(spec=["compile"])
    separator.model_run.layers = [[transformer]]

    separator._configure_model_compilation()

    assert separator.is_torch_compiled is False
    transformer.compile.assert_not_called()
    separator.logger.warning.assert_called_once()


def test_regional_compile_falls_back_to_eager_when_compilation_fails():
    separator = _separator()
    transformer_blocks = [transformer for layer in separator.model_run.layers for transformer in layer]
    existing_call = Mock()
    transformer_blocks[0]._compiled_call_impl = existing_call
    compile_calls = 0

    def compile_then_fail(module, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        if compile_calls == 1:
            module._compiled_call_impl = Mock()
            return
        raise RuntimeError("unsupported")

    with patch.object(torch.nn.Module, "compile", autospec=True, side_effect=compile_then_fail):
        separator._configure_model_compilation()

    assert separator.is_torch_compiled is False
    assert transformer_blocks[0]._compiled_call_impl is existing_call
    assert transformer_blocks[1]._compiled_call_impl is None
    separator.logger.warning.assert_called_once()


def test_regional_compile_restores_original_calls_after_lazy_failure():
    separator = _separator()
    transformer_blocks = separator._regional_compile_targets()
    original_calls = [Mock(), Mock()]
    for transformer, original_call in zip(transformer_blocks, original_calls, strict=True):
        transformer._compiled_call_impl = original_call

    def install_compiled_call(module, **kwargs):
        module._compiled_call_impl = Mock()

    with patch.object(torch.nn.Module, "compile", autospec=True, side_effect=install_compiled_call):
        separator._configure_model_compilation()

    assert separator.is_torch_compiled is True
    assert all(
        transformer._compiled_call_impl is not original_call
        for transformer, original_call in zip(transformer_blocks, original_calls, strict=True)
    )

    expected = torch.ones(1, 2, 8)
    separator.model_run.side_effect = [RuntimeError("backend compilation failed"), (expected,)]

    assert separator._run_roformer_model(torch.zeros(2, 8)) is expected
    assert separator.is_torch_compiled is False
    assert all(
        transformer._compiled_call_impl is original_call
        for transformer, original_call in zip(transformer_blocks, original_calls, strict=True)
    )
    separator.logger.warning.assert_called_once()


def test_regional_compile_retries_eager_when_lazy_compilation_fails():
    separator = _separator()
    transformer_blocks = separator._regional_compile_targets()
    for transformer in transformer_blocks:
        transformer._compiled_call_impl = Mock()
    separator.is_torch_compiled = True
    expected = torch.ones(1, 2, 8)
    separator.model_run.side_effect = [RuntimeError("backend compilation failed"), (expected,)]

    result = separator._run_roformer_model(torch.zeros(2, 8))

    assert result is expected
    assert separator.model_run.call_count == 2
    assert separator.is_torch_compiled is False
    assert all(transformer._compiled_call_impl is None for transformer in transformer_blocks)
    separator.logger.warning.assert_called_once()


def test_regional_compile_can_fall_back_after_an_earlier_successful_forward():
    separator = _separator()
    transformer_blocks = separator._regional_compile_targets()
    for transformer in transformer_blocks:
        transformer._compiled_call_impl = Mock()
    separator.is_torch_compiled = True
    first = torch.ones(1, 2, 8)
    fallback = torch.full((1, 2, 8), 2.0)
    separator.model_run.side_effect = [(first,), RuntimeError("recompile failed"), (fallback,)]

    assert separator._run_roformer_model(torch.zeros(2, 8)) is first
    assert separator._run_roformer_model(torch.zeros(2, 8)) is fallback

    assert separator.model_run.call_count == 3
    assert separator.is_torch_compiled is False
    assert all(transformer._compiled_call_impl is None for transformer in transformer_blocks)
    separator.logger.warning.assert_called_once()


def test_regional_compile_preserves_an_eager_retry_error():
    separator = _separator()
    for transformer in separator._regional_compile_targets():
        transformer._compiled_call_impl = Mock()
    separator.is_torch_compiled = True
    separator.model_run.side_effect = [RuntimeError("compiled path failed"), ValueError("model failed")]

    with pytest.raises(ValueError, match="model failed"):
        separator._run_roformer_model(torch.zeros(2, 8))

    assert separator.model_run.call_count == 2
    assert separator.is_torch_compiled is False
    separator.logger.warning.assert_not_called()


def test_eager_roformer_errors_are_not_retried():
    separator = _separator()
    separator.is_torch_compiled = False
    separator.model_run.side_effect = RuntimeError("model failed")

    with pytest.raises(RuntimeError, match="model failed"):
        separator._run_roformer_model(torch.zeros(2, 8))

    separator.model_run.assert_called_once()
    separator.logger.warning.assert_not_called()
