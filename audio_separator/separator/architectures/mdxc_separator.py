import gc
import os
import sys

import torch
import numpy as np
from rotary_embedding_torch import RotaryEmbedding
from tqdm import tqdm
from ml_collections import ConfigDict
from scipy import signal

from audio_separator.separator.common_separator import CommonSeparator
from audio_separator.separator.execution_policy import NATIVE_FP16
from audio_separator.separator.uvr_lib_v5 import spec_utils
from audio_separator.separator.uvr_lib_v5.device_utils import mps_accumulation_budget_bytes, should_accumulate_on_device, supports_autocast
from audio_separator.separator.uvr_lib_v5.tfc_tdf_v3 import TFC_TDF_net
# Roformer direct constructors removed; loading handled via RoformerLoader in CommonSeparator.


def _estimate_roformer_full_track_buffer_bytes(num_instruments, channels, samples, chunk_size):
    """Estimate float32 overlap-add results, counters, and the chunk window."""
    return (2 * num_instruments * channels * samples + chunk_size) * 4


def _estimate_mdxc_full_track_buffer_bytes(num_stems, channels, padded_length):
    """Estimate float32 padded inputs, concatenation temporaries, and outputs."""
    full_track_copies = 2 + max(num_stems, 1)
    return full_track_copies * channels * padded_length * 4


def _mdxc_inference_device(torch_device, torch_device_cpu, logger):
    """Pick the inference device for MDXC-family (incl. RoFormer) models.

    All code-level DirectML incompatibilities in these models are fixed
    (state-dict loading, complex ops, SDPA, rotary embedding, einsum
    lowering), but torch-directml's allocator cannot sustain their chunked
    inference loops — it fails with 'DML allocator out of memory' after a
    few chunks regardless of segment size (upstream limitation; verified on
    a 16GB T4, torch-directml 0.2.5). Until that is fixed upstream, run
    these models on CPU; MDX and VR stay GPU-accelerated via DirectML.
    Set AUDIO_SEPARATOR_FORCE_DML_MDXC=1 to attempt DirectML anyway.
    (Issue #292)
    """
    if getattr(torch_device, "type", None) != "privateuseone":
        return torch_device
    if os.environ.get("AUDIO_SEPARATOR_FORCE_DML_MDXC"):
        logger.warning("AUDIO_SEPARATOR_FORCE_DML_MDXC set — attempting MDXC/RoFormer on DirectML (may exhaust GPU memory).")
        return torch_device
    logger.warning(
        "MDXC/RoFormer models currently run on CPU under DirectML: torch-directml's "
        "allocator cannot sustain their chunked inference ('DML allocator out of "
        "memory', upstream limitation). MDX and VR models remain GPU-accelerated. "
        "Set AUDIO_SEPARATOR_FORCE_DML_MDXC=1 to attempt DirectML anyway."
    )
    return torch_device_cpu if torch_device_cpu is not None else torch.device("cpu")


def _release_dml_memory_if_needed(device):
    """Work around torch-directml's cross-iteration allocator leak.

    torch-directml (privateuseone) does not reliably reuse freed blocks
    across inference iterations — long chunk loops die with 'DML allocator
    out of memory' after a few batches even though each batch fits. Its
    0.2.x API added torch_directml.empty_cache() for exactly this; call it
    (plus a gc pass to drop deferred references) after each batch on DML
    only. No-op everywhere else and on older torch-directml. (Issue #292)
    """
    if getattr(device, "type", None) != "privateuseone":
        return
    gc.collect()
    try:
        import torch_directml

        if hasattr(torch_directml, "empty_cache"):
            torch_directml.empty_cache()
    except Exception:  # pragma: no cover — defensive: never break inference
        pass


def _roformer_chunk_window(chunk_size, device=None):
    """Cross-fade weights for overlapping Roformer chunks.

    A Hann window fades to zero, so a chunk has no weight where it starts or ends.
    Hamming stops at 0.08, which left an audible click at chunk joins. The small
    floor keeps the first and last samples of the track, covered by one chunk
    only, recoverable when the sum is divided by the total weight.
    """
    window = signal.windows.hann(chunk_size, sym=False) + 1e-5
    return torch.tensor(window, dtype=torch.float32, device=device)


# Dynamo keeps at most eight graphs per function for the whole process. Every
# chunk shape needs two, one each for the time and frequency transformers, so
# this leaves half of them for the dynamic graphs that cover all other shapes.
MAX_STATIC_COMPILE_SHAPES = 2


class MDXCSeparator(CommonSeparator):
    """
    MDXCSeparator is responsible for separating audio sources using MDXC models.
    It initializes with configuration parameters and prepares the model for separation tasks.
    """

    # Chunk shapes compiled with static shapes in this process, by model family.
    _static_compile_shapes = {}

    def __init__(self, common_config, arch_config):
        # Any configuration values which can be shared between architectures should be set already in CommonSeparator,
        # e.g. user-specified functionality choices (self.output_single_stem) or common model parameters (self.primary_stem_name)
        super().__init__(config=common_config)

        # Model data is basic overview metadata about the model, e.g. which stem is primary and whether it's a karaoke model
        # It's loaded in from model_data_new.json in Separator.load_model and there are JSON examples in that method
        # The instance variable self.model_data is passed through from Separator and set in CommonSeparator
        self.logger.debug(f"Model data: {self.model_data}")

        # DirectML: run MDXC-family models on CPU until torch-directml's
        # allocator can sustain them (see _mdxc_inference_device).
        self.torch_device = _mdxc_inference_device(self.torch_device, self.torch_device_cpu, self.logger)

        # Arch Config is the MDXC architecture specific user configuration options, which should all be configurable by the user
        # either by their Separator class instantiation or by passing in a CLI parameter.
        # While there are similarities between architectures for some of these (e.g. batch_size), they are deliberately configured
        # this way as they have architecture-specific default values.
        self.segment_size = arch_config.get("segment_size", 256)

        # Whether or not to use the segment size from model config, or the default
        # The segment size is set based on the value provided in a chosen model's associated config file (yaml).
        self.override_model_segment_size = arch_config.get("override_model_segment_size", False)

        inference_config = self.model_data.get("inference", {})
        overlap = arch_config.get("overlap")
        if overlap is None:
            overlap = inference_config.get("num_overlap")
        if overlap is None:
            overlap = 8

        batch_size = arch_config.get("batch_size")
        if batch_size is None:
            batch_size = inference_config.get("batch_size")
        if batch_size is None:
            batch_size = 1

        if overlap <= 0:
            raise ValueError("MDXC overlap must be greater than zero")
        if batch_size <= 0:
            raise ValueError("MDXC batch size must be greater than zero")

        self.overlap = overlap
        self.batch_size = batch_size

        # Amount of pitch shift to apply during processing (this does NOT affect the pitch of the output audio):
        # • Whole numbers indicate semitones.
        # • Using higher pitches may cut the upper bandwidth, even in high-quality models.
        # • Upping the pitch can be better for tracks with deeper vocals.
        # • Dropping the pitch may take more processing time but works well for tracks with high-pitched vocals.
        self.pitch_shift = arch_config.get("pitch_shift", 0)

        self.process_all_stems = arch_config.get("process_all_stems", True)

        self.logger.debug(f"MDXC arch params: batch_size={self.batch_size}, segment_size={self.segment_size}, overlap={self.overlap}")
        self.logger.debug(f"MDXC arch params: override_model_segment_size={self.override_model_segment_size}, pitch_shift={self.pitch_shift}")
        self.logger.debug(f"MDXC multi-stem params: process_all_stems={self.process_all_stems}")

        # Align Roformer detection flag with CommonSeparator to ensure consistent stats/logging
        self.is_roformer = getattr(self, "is_roformer_model", False)

        self.load_model()

        self.primary_source = None
        self.secondary_source = None
        self.audio_file_path = None
        self.audio_file_base = None

        # Only mark primary stem as main target for single-target models.
        # Multi-stem models should not trigger residual subtraction logic.
        self.is_primary_stem_main_target = bool(self.model_data_cfgdict.training.target_instrument)

        self.logger.debug(f"is_primary_stem_main_target: {self.is_primary_stem_main_target}")

        self.logger.info("MDXC Separator initialisation complete")

    def load_model(self):
        """
        Load the model into memory from file on disk, initialize it with config from the model data,
        and prepare for inferencing using hardware accelerated Torch device.
        """
        self.logger.debug("Loading checkpoint model for inference...")

        self.model_data_cfgdict = ConfigDict(self.model_data)

        try:
            if self.is_roformer:
                # Use the RoformerLoader exclusively; no legacy fallback
                self.logger.debug("Loading Roformer model via RoformerLoader...")
                load_device = "cpu" if self.torch_device.type == "mps" and self.use_native_fp16 else str(self.torch_device)
                result = self.roformer_loader.load_model(
                    model_path=self.model_path,
                    config=self.model_data,
                    device=load_device,
                )

                if getattr(result, "success", False) and getattr(result, "model", None) is not None:
                    self.model_run = result.model
                    self.roformer_model_type = getattr(result, "model_info", {}).get("model_type")
                    self._configure_model_precision()
                    self.model_run.to(self.torch_device).eval()
                    self._configure_model_compilation()
                else:
                    error_msg = getattr(result, "error_message", "RoformerLoader unsuccessful")
                    self.logger.error(f"Failed to load Roformer model: {error_msg}")
                    raise RuntimeError(error_msg)

            else:
                self.logger.debug("Loading TFC_TDF_net model...")
                self.model_run = TFC_TDF_net(self.model_data_cfgdict, device=self.torch_device)
                self.logger.debug("Loading model onto cpu")
                # For some reason loading the state onto a hardware accelerated devices causes issues, 
                # so we load it onto CPU first then move it to the device
                self.model_run.load_state_dict(torch.load(self.model_path, map_location="cpu", weights_only=True))
                self.model_run.to(self.torch_device).eval()

        except RuntimeError as e:
            self.logger.error(f"Error: {e}")
            self.logger.error("An error occurred while loading the model file. This often occurs when the model file is corrupt or incomplete.")
            self.logger.error(f"Please try deleting the model file from {self.model_path} and run audio-separator again to re-download it.")
            sys.exit(1)

    def _configure_model_precision(self):
        """Apply the resolved precision policy for the loaded RoFormer model."""
        model_family = self.roformer_model_type
        if model_family is None:
            class_name = self.model_run.__class__.__name__
            model_family = {
                "MelBandRoformer": "mel_band_roformer",
                "BSRoformer": "bs_roformer",
            }.get(class_name, "roformer")

        self.resolve_execution_policy(model_family)
        self.is_native_fp16 = self.effective_precision == NATIVE_FP16
        if not self.is_native_fp16:
            return

        # Preserve full-precision rotary angles before converting the rest of the model.
        rotary_frequencies = [
            (module, module.freqs.detach().float().clone())
            for module in self.model_run.modules()
            if isinstance(module, RotaryEmbedding)
        ]
        self.model_run.half()
        for rotary_embedding, frequencies in rotary_frequencies:
            rotary_embedding.freqs.data = frequencies.to(rotary_embedding.freqs.device)
            rotary_embedding.cached_freqs = None

        self.logger.info("Using native float16 for %s on %s.", model_family, self.torch_device.type)

    def _configure_model_compilation(self):
        """Compile repeated RoFormer modules when the resolved policy allows it."""
        self.is_torch_compiled = False
        self.effective_torch_compile = False
        if not self._should_torch_compile:
            return

        # Resolve this once before Dynamo traces the shared rotary helper.
        supports_autocast(self.torch_device)

        targets = self._regional_compile_targets()
        if not all(callable(getattr(target, "compile", None)) for target in targets):
            self.logger.warning("Skipping regional torch.compile: this PyTorch build does not provide Module.compile().")
            return
        if not all(hasattr(target, "_compiled_call_impl") for target in targets):
            self.logger.warning(
                "Skipping regional torch.compile: this PyTorch build cannot safely restore eager module calls."
            )
            return

        self._regional_compile_original_calls = [
            (target, target._compiled_call_impl) for target in targets
        ]

        # Kernels for a fixed shape are faster on MPS, and every chunk of an input
        # longer than one chunk has the same shape.
        self._uses_static_compile_shapes = getattr(getattr(self, "torch_device", None), "type", None) == "mps"
        compile_options = {"dynamic": False} if self._uses_static_compile_shapes else {}

        try:
            for target in targets:
                target.compile(**compile_options)
        except Exception as exc:
            self._disable_model_compilation()
            self.logger.warning(f"Regional torch.compile could not be enabled; continuing with eager inference: {exc}")
            return

        self.is_torch_compiled = True
        self.effective_torch_compile = True
        model_family = getattr(self, "roformer_model_type", self.model_run.__class__.__name__)
        device_type = getattr(getattr(self, "torch_device", None), "type", "unknown")
        self.logger.info("Using regional torch.compile for %s on %s.", model_family, device_type)

    def _regional_compile_targets(self):
        """Return the repeated modules used by regional compilation on the current device."""
        transformer_blocks = [transformer for layer in self.model_run.layers for transformer in layer]
        device_type = getattr(getattr(self, "torch_device", None), "type", None)
        if device_type != "mps":
            return transformer_blocks
        return [target for transformer in transformer_blocks for target in self._mps_compile_targets(transformer)]

    @staticmethod
    def _mps_compile_targets(transformer):
        """Return the parts of a transformer block that are worth compiling on MPS.

        torch.compile lowers nn.Linear to addmm on flattened inputs. On MPS that
        is up to three times slower than the kernel nn.Linear itself uses, and
        native float16 is hit hardest because Inductor keeps addmm fused for half
        dtypes. Normalization, rotary rotation and head gating do gain from
        compilation, so only those are compiled and the Linear and attention
        calls between them stay eager.

        Linear-attention blocks do not have this split and are compiled whole.
        """
        layers = getattr(transformer, "layers", None)
        if not layers or not all(hasattr(attention, "split_heads") for attention, _ in layers):
            return [transformer]

        targets = []
        for attention, feed_forward in layers:
            targets += [attention.norm, attention.split_heads, attention.merge_heads, feed_forward.net[0]]
        if not isinstance(transformer.norm, torch.nn.Identity):
            targets.append(transformer.norm)
        return targets

    def _limit_static_compile_shapes(self, chunk_length):
        """Switch to dynamic shapes when static ones would exhaust Dynamo's graph limit.

        Past that limit Dynamo runs every new shape eagerly for the rest of the
        process, so many short inputs of different lengths, or several models,
        would silently disable compilation for whatever is separated next.
        """
        if not getattr(self, "_uses_static_compile_shapes", False):
            return

        shapes = self._static_compile_shapes.setdefault(self.roformer_model_type, set())
        shape = (self.model_path, self.effective_precision, chunk_length)
        if shape in shapes:
            return
        if len(shapes) < MAX_STATIC_COMPILE_SHAPES:
            shapes.add(shape)
            return

        self._uses_static_compile_shapes = False
        for target in self._regional_compile_targets():
            target.compile()
        self.logger.debug("Compiling for dynamic shapes from now on: %d static shapes are already in use.", len(shapes))

    def _disable_model_compilation(self):
        """Restore regional compile targets to their pre-compilation call implementations."""
        original_calls = getattr(self, "_regional_compile_original_calls", None)
        if original_calls is None:
            original_calls = [
                (target, None)
                for target in self._regional_compile_targets()
                if hasattr(target, "_compiled_call_impl")
            ]
        for target, original_call in original_calls:
            target._compiled_call_impl = original_call
        self._uses_static_compile_shapes = False
        self.is_torch_compiled = False
        self.effective_torch_compile = False

    def _run_roformer_model(self, part):
        """Run one RoFormer chunk and restore pre-compilation calls after a lazy compile failure."""
        try:
            self._limit_static_compile_shapes(part.shape[-1])
            return self.model_run(part.unsqueeze(0))[0]
        except Exception as exc:
            if not getattr(self, "is_torch_compiled", False):
                raise

            self._disable_model_compilation()
            output = self.model_run(part.unsqueeze(0))[0]
            self.logger.warning(
                "Regional torch.compile failed during inference; retried this chunk successfully using the "
                f"pre-compilation module calls: {exc}"
            )
            return output

    def separate(self, audio_file_path, custom_output_names=None, *, return_numpy=False):
        """
        Separates the audio file into primary and secondary sources based on the model's configuration.
        It processes the mix, demixes it into sources, and saves files or returns stem arrays.

        Args:
            audio_file_path (str or np.ndarray): Input file path, or audio frames in numpy mode.
            custom_output_names (dict, optional): Custom names for the output files. Defaults to None.
            return_numpy (bool): Accept an audio array and return stems without writing files.

        Returns:
            list or dict: Output file paths, or stem names mapped to audio arrays.
        """
        self.primary_source = None
        self.secondary_source = None

        if return_numpy:
            self.clear_file_specific_paths()
            mix = self.prepare_mix(audio_file_path)
        else:
            self.audio_file_path = audio_file_path
            self.audio_file_base = os.path.splitext(os.path.basename(audio_file_path))[0]

            self.logger.debug(f"Preparing mix for input audio file {self.audio_file_path}...")
            mix = self.prepare_mix(self.audio_file_path)

        # Short inputs need the configured segment size, but this automatic
        # override must not persist when the separator instance is reused.
        audio_duration_seconds = mix.shape[1] / self.sample_rate
        override_model_segment_size = self._use_model_segment_override(audio_duration_seconds)

        self.logger.debug("Normalizing mix before demixing...")
        mix = spec_utils.normalize(wave=mix, max_peak=self.normalization_threshold, min_peak=self.amplification_threshold)

        source = self.demix(mix=mix, override_model_segment_size=override_model_segment_size)
        self.logger.debug("Demixing completed.")

        if return_numpy:
            if isinstance(source, dict):
                training = self.model_data_cfgdict.training
                stem_names = [training.target_instrument] if training.target_instrument else training.instruments
                if not (self.process_all_stems and len(stem_names) > 2):
                    stem_names = [self.secondary_stem_name, self.primary_stem_name]
                sources = {name: source[name] for name in stem_names}
            else:
                sources = {self.primary_stem_name: source}
            return {
                name: self._prepare_numpy_stem(stem.T)
                for name, stem in sources.items()
                if not self.output_single_stem or self.output_single_stem.lower() == name.lower()
            }

        output_files = []
        self.logger.debug("Processing output files...")

        if isinstance(source, dict):
            self.logger.debug("Source is a dict, processing each stem...")
            
            stem_list = []
            if self.model_data_cfgdict.training.target_instrument:
                stem_list = [self.model_data_cfgdict.training.target_instrument]
            else:
                stem_list = self.model_data_cfgdict.training.instruments
            
            self.logger.debug(f"Available stems: {stem_list}")

            is_multi_stem_model = len(stem_list) > 2
            should_process_all_stems = self.process_all_stems and is_multi_stem_model
            
            if should_process_all_stems:
                self.logger.debug("Processing all stems from multi-stem model...")
                for stem_name in stem_list:
                    stem_output_path = self.get_stem_output_path(stem_name, custom_output_names)
                    stem_source = spec_utils.normalize(
                        wave=source[stem_name], 
                        max_peak=self.normalization_threshold, 
                        min_peak=self.amplification_threshold
                    ).T
                    
                    self.logger.info(f"Saving {stem_name} stem to {stem_output_path}...")
                    self.final_process(stem_output_path, stem_source, stem_name)
                    output_files.append(stem_output_path)
            else:
                # Standard processing for primary and secondary stems
                if not isinstance(self.primary_source, np.ndarray):
                    self.logger.debug(f"Normalizing primary source for primary stem {self.primary_stem_name}...")
                    self.primary_source = spec_utils.normalize(
                        wave=source[self.primary_stem_name], 
                        max_peak=self.normalization_threshold, 
                        min_peak=self.amplification_threshold
                    ).T

                if not isinstance(self.secondary_source, np.ndarray):
                    self.logger.debug(f"Normalizing secondary source for secondary stem {self.secondary_stem_name}...")
                    self.secondary_source = spec_utils.normalize(
                        wave=source[self.secondary_stem_name], 
                        max_peak=self.normalization_threshold, 
                        min_peak=self.amplification_threshold
                    ).T

                if not self.output_single_stem or self.output_single_stem.lower() == self.secondary_stem_name.lower():
                    self.secondary_stem_output_path = self.get_stem_output_path(self.secondary_stem_name, custom_output_names)

                    self.logger.info(f"Saving {self.secondary_stem_name} stem to {self.secondary_stem_output_path}...")
                    self.final_process(self.secondary_stem_output_path, self.secondary_source, self.secondary_stem_name)
                    output_files.append(self.secondary_stem_output_path)
                
                if not self.output_single_stem or self.output_single_stem.lower() == self.primary_stem_name.lower():
                    self.primary_stem_output_path = self.get_stem_output_path(self.primary_stem_name, custom_output_names)
                    
                    self.logger.info(f"Saving {self.primary_stem_name} stem to {self.primary_stem_output_path}...")
                    self.final_process(self.primary_stem_output_path, self.primary_source, self.primary_stem_name)
                    output_files.append(self.primary_stem_output_path)

        else:
            # Handle case when source is not a dictionary (single source model)
            if not self.output_single_stem or self.output_single_stem.lower() == self.primary_stem_name.lower():
                self.primary_stem_output_path = self.get_stem_output_path(self.primary_stem_name, custom_output_names)

                if not isinstance(self.primary_source, np.ndarray):
                    self.primary_source = source.T

                self.logger.info(f"Saving {self.primary_stem_name} stem to {self.primary_stem_output_path}...")
                self.final_process(self.primary_stem_output_path, self.primary_source, self.primary_stem_name)
                output_files.append(self.primary_stem_output_path)

        return output_files

    def _use_model_segment_override(self, audio_duration_seconds: float) -> bool:
        """Resolve the segment-size override for one input without mutating the separator."""
        is_short_audio = audio_duration_seconds < 10.0
        if is_short_audio and not self.override_model_segment_size:
            self.logger.warning(f"Audio duration ({audio_duration_seconds:.2f}s) is less than 10 seconds.")
            self.logger.warning("Automatically enabling override_model_segment_size for better processing of short audio.")
        return self.override_model_segment_size or is_short_audio

    def pitch_fix(self, source, sr_pitched, orig_mix):
        """
        Change the pitch of the source audio by a number of semitones.

        Args:
            source (np.ndarray): The source audio to be pitch-shifted.
            sr_pitched (int): The sample rate of the pitch-shifted audio.
            orig_mix (np.ndarray): The original mix, used to match the shape of the pitch-shifted audio.

        Returns:
            np.ndarray: The pitch-shifted source audio.
        """
        source = spec_utils.change_pitch_semitones(source, sr_pitched, semitone_shift=self.pitch_shift)[0]
        source = spec_utils.match_array_shapes(source, orig_mix)
        return source

    def overlap_add(self, result, x, weights, start, length):
        """
        Adds the overlapping part of the result to the result tensor.
        """
        # Guard against minor shape mismatches from model output length
        # Use the minimum of provided lengths to avoid broadcasting errors
        safe_len = min(length, x.shape[-1], weights.shape[0])
        if safe_len > 0:
            result[..., start : start + safe_len] += x[..., :safe_len] * weights[:safe_len]
        return result

    @staticmethod
    def _roformer_chunk_starts(audio_length: int, chunk_size: int, step: int) -> list[int]:
        """Return a chunk schedule that covers the input without repeating the tail chunk."""
        if audio_length < 0:
            raise ValueError("audio_length must be greater than or equal to 0.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if step <= 0 or step > chunk_size:
            raise ValueError("step must be greater than 0 and less than or equal to chunk_size.")

        starts = []
        for offset in range(0, audio_length, step):
            if offset + chunk_size >= audio_length:
                tail_start = max(audio_length - chunk_size, 0)
                if not starts or starts[-1] != tail_start:
                    starts.append(tail_start)
                break
            starts.append(offset)
        return starts

    def demix(self, mix: np.ndarray, override_model_segment_size: bool | None = None) -> dict:
        """
        Demixes the input mix into primary and secondary sources using the model and model data.

        Args:
            mix (np.ndarray): The mix to be demixed.
            override_model_segment_size (bool | None): Segment-size override for this input.
        Returns:
            dict: A dictionary containing the demixed sources.
        """
        orig_mix = mix
        if override_model_segment_size is None:
            override_model_segment_size = self.override_model_segment_size

        if self.pitch_shift != 0:
            self.logger.debug(f"Shifting pitch by -{self.pitch_shift} semitones...")
            mix, sample_rate = spec_utils.change_pitch_semitones(mix, self.sample_rate, semitone_shift=-self.pitch_shift)

        if self.is_roformer:
            # Note: Currently, for Roformer models, `batch_size` is not utilized due to negligible performance improvements.

            mix = torch.tensor(mix, dtype=torch.float32)

            if override_model_segment_size:
                mdx_segment_size = self.segment_size
                self.logger.debug(f"Using configured segment size: {mdx_segment_size}")
            else:
                mdx_segment_size = self.model_data_cfgdict.inference.dim_t
                self.logger.debug(f"Using model default segment size: {mdx_segment_size}")

            # num_stems aka "S" in UVR
            num_stems = 1 if self.model_data_cfgdict.training.target_instrument else len(self.model_data_cfgdict.training.instruments)
            self.logger.debug(f"Number of stems: {num_stems}")

            # chunk_size aka "C" in UVR
            # IMPORTANT: For Roformer models, use the model's STFT hop length to derive the temporal chunk size
            stft_hop_len = getattr(self.model_data_cfgdict.model, "stft_hop_length", None)
            if stft_hop_len is None:
                # Fallback to audio.hop_length if not present, but log for visibility
                stft_hop_len = self.model_data_cfgdict.audio.hop_length
                self.logger.debug(
                    f"Model.stft_hop_length missing; falling back to audio.hop_length={stft_hop_len}"
                )

            chunk_size = int(stft_hop_len) * (int(mdx_segment_size) - 1)
            self.logger.debug(
                f"Chunk size: {chunk_size} (using stft_hop_length={stft_hop_len} and dim_t={mdx_segment_size})"
            )

            # MDXC overlap is the number of overlapping prediction windows.
            step = chunk_size // self.overlap
            if step <= 0:
                raise ValueError(f"MDXC overlap ({self.overlap}) must not exceed chunk size ({chunk_size})")
            self.logger.debug(f"Step: {step} (overlap={self.overlap})")

            device = next(self.model_run.parameters()).device
            req_shape = (len(self.model_data_cfgdict.training.instruments),) + tuple(mix.shape)
            estimated_buffer_bytes = _estimate_roformer_full_track_buffer_bytes(
                num_instruments=req_shape[0],
                channels=req_shape[1],
                samples=req_shape[2],
                chunk_size=chunk_size,
            )
            accumulate_on_device = should_accumulate_on_device(device, estimated_buffer_bytes)
            accumulation_device = device if accumulate_on_device else torch.device("cpu")
            if device.type == "mps" and not accumulate_on_device:
                self.logger.info(
                    "Keeping the overlap-add result/counter buffers on CPU for this input to limit MPS memory use; "
                    "model inference still runs on MPS "
                    f"(estimated full-track buffers: {estimated_buffer_bytes / 1024**3:.2f} GiB, "
                    f"budget: {mps_accumulation_budget_bytes() / 1024**3:.2f} GiB)."
                )

            # Keep overlap-add buffers next to the model on unified-memory MPS devices.
            window = _roformer_chunk_window(chunk_size, accumulation_device)

            with torch.no_grad():
                result = torch.zeros(req_shape, dtype=torch.float32, device=accumulation_device)
                counter = torch.zeros(req_shape, dtype=torch.float32, device=accumulation_device)

                chunk_starts = self._roformer_chunk_starts(mix.shape[1], chunk_size, step)
                for start_idx in tqdm(chunk_starts):
                    part = mix[:, start_idx : start_idx + chunk_size]
                    length = part.shape[-1]
                    part = part.to(device)
                    x = self._run_roformer_model(part)
                    if x.device != accumulation_device:
                        x = x.to(accumulation_device)
                    _release_dml_memory_if_needed(device)
                    result = self.overlap_add(result, x, window, start_idx, length)
                    safe_len = min(length, x.shape[-1], window.shape[0])
                    if safe_len > 0:
                        counter[..., start_idx : start_idx + safe_len] += window[:safe_len]

            counter.clamp_(min=1e-10)
            result.div_(counter)
            inferenced_outputs = result
            del counter

        else:
            try:
                num_stems = self.model_run.num_target_instruments
            except AttributeError:
                num_stems = self.model_run.module.num_target_instruments
            self.logger.debug(f"Number of stems: {num_stems}")

            if override_model_segment_size:
                mdx_segment_size = self.segment_size
                self.logger.debug(f"Using configured segment size: {mdx_segment_size}")
            else:
                mdx_segment_size = self.model_data_cfgdict.inference.dim_t
                self.logger.debug(f"Using model default segment size: {mdx_segment_size}")

            chunk_size = self.model_data_cfgdict.audio.hop_length * (mdx_segment_size - 1)
            self.logger.debug(f"Chunk size: {chunk_size}")

            hop_size = chunk_size // self.overlap
            self.logger.debug(f"Hop size: {hop_size}")

            mix_shape = mix.shape[1]
            pad_size = hop_size - (mix_shape - chunk_size) % hop_size
            self.logger.debug(f"Pad size: {pad_size}")

            padded_length = mix_shape + pad_size + 2 * (chunk_size - hop_size)
            estimated_buffer_bytes = _estimate_mdxc_full_track_buffer_bytes(
                num_stems=num_stems,
                channels=mix.shape[0],
                padded_length=padded_length,
            )
            accumulate_on_device = should_accumulate_on_device(self.torch_device, estimated_buffer_bytes)
            accumulation_device = self.torch_device if accumulate_on_device else torch.device("cpu")
            if self.torch_device.type == "mps" and not accumulate_on_device:
                self.logger.info(
                    "Keeping the padded mix and accumulated_outputs on CPU for this input to limit MPS memory use; "
                    "model inference still runs on MPS "
                    f"(estimated full-track buffers: {estimated_buffer_bytes / 1024**3:.2f} GiB, "
                    f"budget: {mps_accumulation_budget_bytes() / 1024**3:.2f} GiB)."
                )

            mix = torch.tensor(mix, dtype=torch.float32, device=accumulation_device)

            mix = torch.cat(
                [
                    torch.zeros(2, chunk_size - hop_size, device=accumulation_device),
                    mix,
                    torch.zeros(2, pad_size + chunk_size - hop_size, device=accumulation_device),
                ],
                1,
            )
            self.logger.debug(f"Mix shape: {mix.shape}")

            chunks = mix.unfold(1, chunk_size, hop_size).transpose(0, 1)
            self.logger.debug(f"Chunks length: {len(chunks)} and shape: {chunks.shape}")

            batches = [chunks[i : i + self.batch_size] for i in range(0, len(chunks), self.batch_size)]
            self.logger.debug(f"Batch size: {self.batch_size}, number of batches: {len(batches)}")

            # accumulated_outputs is used to accumulate the output from processing each batch of chunks through the model.
            # It starts as a tensor of zeros and is updated in-place as the model processes each batch.
            # The variable holds the combined result of all processed batches, which, after post-processing, represents the separated audio sources.
            accumulated_outputs = (
                torch.zeros(num_stems, *mix.shape, device=accumulation_device) if num_stems > 1 else torch.zeros_like(mix)
            )

            with torch.no_grad():
                count = 0
                for batch in tqdm(batches):
                    # Since the model processes the audio data in batches, single_batch_result temporarily holds the model's output
                    # for each batch before it is accumulated into accumulated_outputs.
                    single_batch_result = self.model_run(batch.to(self.torch_device))

                    # Each individual output tensor from the current batch's processing result.
                    # Since single_batch_result can contain multiple output tensors (one for each piece of audio in the batch),
                    # individual_output is used to iterate through these tensors and accumulate them into accumulated_outputs.
                    for individual_output in single_batch_result:
                        if individual_output.device != accumulation_device:
                            individual_output = individual_output.to(accumulation_device)
                        accumulated_outputs[..., count * hop_size : count * hop_size + chunk_size] += individual_output
                        count += 1

                    del single_batch_result
                    _release_dml_memory_if_needed(self.torch_device)

            self.logger.debug("Calculating inferenced outputs based on accumulated outputs and overlap")
            accumulated_outputs.div_(self.overlap)
            inferenced_outputs = accumulated_outputs[..., chunk_size - hop_size : -(pad_size + chunk_size - hop_size)]
            self.logger.debug("Releasing the local accumulator reference after selecting the output view")
            del accumulated_outputs

        if num_stems > 1:
            self.logger.debug("Number of stems is greater than 1, detaching individual sources and correcting pitch if necessary...")

            sources = {}

            # Iterates over each instrument specified in the model's configuration and its corresponding separated audio source.
            # self.model_data_cfgdict.training.instruments provides the list of stems.
            # estimated_sources.cpu().detach().numpy() converts the separated sources tensor to a NumPy array for processing.
            # Each iteration provides an instrument name ('key') and its separated audio ('value') for further processing.
            for key, value in zip(self.model_data_cfgdict.training.instruments, inferenced_outputs.cpu().detach().numpy()):
                self.logger.debug(f"Processing instrument: {key}")
                if self.pitch_shift != 0:
                    self.logger.debug(f"Applying pitch correction for {key}")
                    sources[key] = self.pitch_fix(value, sample_rate, orig_mix)
                else:
                    sources[key] = value

            # Residual subtraction is only applicable for single-target models (not multi-stem)
            if self.is_primary_stem_main_target and num_stems == 1:
                self.logger.debug(f"Primary stem: {self.primary_stem_name} is main target, detaching and matching array shapes if necessary...")
                if sources[self.primary_stem_name].shape[1] != orig_mix.shape[1]:
                    sources[self.primary_stem_name] = spec_utils.match_array_shapes(sources[self.primary_stem_name], orig_mix)
                sources[self.secondary_stem_name] = orig_mix - sources[self.primary_stem_name]

            self.logger.debug("Deleting inferenced outputs to free up memory")
            del inferenced_outputs

            self.logger.debug("Returning separated sources")
            return sources
        else:
            self.logger.debug("Processing single source...")

            if self.is_roformer:
                sources = {k: v.cpu().detach().numpy() for k, v in zip([self.model_data_cfgdict.training.target_instrument], inferenced_outputs)}
                inferenced_output = sources[self.model_data_cfgdict.training.target_instrument]
            else:
                inferenced_output = inferenced_outputs.cpu().detach().numpy()

            self.logger.debug("Demix process completed for single source.")

            self.logger.debug("Deleting inferenced outputs to free up memory")
            del inferenced_outputs

            # For single-target models (e.g., karaoke), also return the residual as secondary
            if self.pitch_shift != 0:
                self.logger.debug("Applying pitch correction for single instrument")
                primary = self.pitch_fix(inferenced_output, sample_rate, orig_mix)
            else:
                primary = inferenced_output

            if self.is_primary_stem_main_target:
                self.logger.debug("Single-target model detected; computing residual secondary stem from original mix")
                # Ensure shapes match before residual subtraction
                if primary.shape[1] != orig_mix.shape[1]:
                    primary = spec_utils.match_array_shapes(primary, orig_mix)
                secondary = orig_mix - primary
                return {
                    self.primary_stem_name: primary,
                    self.secondary_stem_name: secondary,
                }

            self.logger.debug("Returning inferenced output for single instrument")
            return primary
