import argparse
import os
import sys
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np
import soundcard as sc
import torch
import tqdm

from . import _MODELS, _download
from .audio import CHUNK_LENGTH, N_SAMPLES, SAMPLE_RATE, N_FFT, HOP_LENGTH, CHUNK_LENGTH, N_FRAMES, N_SAMPLES_PER_TOKEN, FRAMES_PER_SECOND, TOKENS_PER_SECOND, log_mel_spectrogram, pad_or_trim
from .model import Whisper
from .tokenizer import LANGUAGES, TO_LANGUAGE_CODE, get_tokenizer
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from .utils import (
    exact_div,
    format_timestamp,
    get_end,
    get_writer,
    make_safe,
    optional_float,
    optional_int,
    str2bool,
    compression_ratio
)
from .decoding import DecodingOptions, DecodingResult, SuppressBlank, SuppressTokens, ApplyTimestampRules, MaximumLikelihoodRanker
_NUMPY_FROMSTRING = np.fromstring
import time
from .tokenizer import Tokenizer


def _patch_soundcard_numpy() -> None:
    if os.name != "nt":
        return

    try:
        import soundcard.mediafoundation as mediafoundation
    except ImportError:
        return

    patched_fromstring = getattr(mediafoundation.numpy, "fromstring", None)
    if getattr(patched_fromstring, "__name__", "") == "_compat_fromstring":
        return

    def _compat_fromstring(buffer, dtype=float, count=-1, sep=""):
        if sep == "":
            return np.frombuffer(buffer, dtype=dtype, count=count)
        return _NUMPY_FROMSTRING(buffer, dtype=dtype, count=count, sep=sep)

    mediafoundation.numpy.fromstring = _compat_fromstring
    warnings.filterwarnings(
        "ignore",
        message="data discontinuity in recording",
        category=mediafoundation.SoundcardRuntimeWarning,
    )


_patch_soundcard_numpy()


def _synchronize_device(device: Union[str, torch.device]) -> None:
    if isinstance(device, torch.device):
        device_type = device.type
    else:
        device_type = str(device).split(":", 1)[0]

    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()


@dataclass(frozen=True)
class AudioSampleView:
    requested_start: int
    requested_end: int
    actual_start: int
    actual_end: int
    samples: np.ndarray

    def get_from(self, start: int) -> "AudioSampleView":
        new_requested_start = max(start, self.requested_start)
        new_actual_start = max(start, self.actual_start)
        sample_offset = max(0, new_actual_start - self.actual_start)

        return AudioSampleView(
            requested_start=new_requested_start,
            requested_end=self.requested_end,
            actual_start=new_actual_start,
            actual_end=self.actual_end,
            samples=self.samples[sample_offset:],
        )

    def get_latest_samples(self, sample_num: int) -> "AudioSampleView":
        if sample_num < 0:
            raise ValueError("sample_num must be >= 0")

        new_actual_start = max(self.actual_start, self.actual_end - sample_num)
        new_requested_start = max(self.requested_start, self.requested_end - sample_num)
        sample_offset = max(0, new_actual_start - self.actual_start)

        return AudioSampleView(
            requested_start=new_requested_start,
            requested_end=self.requested_end,
            actual_start=new_actual_start,
            actual_end=self.actual_end,
            samples=self.samples[sample_offset:],
        )


class AudioSampleBuffer:
    def __init__(self, max_samples: int):
        self._max_samples = max_samples
        self._segments: Deque[tuple[int, int, np.ndarray]] = deque()
        self._start_offset = 0
        self._next_offset = 0
        self._closed = False
        self._error: Optional[BaseException] = None
        self._condition = threading.Condition()

    def get_time_unit_hz(self) -> int:
        return SAMPLE_RATE

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def set_error(self, exc: BaseException) -> None:
        with self._condition:
            self._error = exc
            self._closed = True
            self._condition.notify_all()

    def advance(self, sample_count: int) -> None:
        if sample_count < 0:
            raise ValueError("sample_count must be >= 0")

        if sample_count == 0:
            return

        with self._condition:
            self._next_offset += sample_count
            self._trim_locked()
            self._condition.notify_all()

    def append_chunk(self, samples: np.ndarray, leading_gap_samples: int = 0) -> None:
        if leading_gap_samples < 0:
            raise ValueError("leading_gap_samples must be >= 0")

        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.size == 0:
            self.advance(leading_gap_samples)
            return

        stored = chunk.copy()
        with self._condition:
            chunk_start = self._next_offset + leading_gap_samples
            chunk_end = chunk_start + stored.shape[0]
            self._next_offset = chunk_end
            self._segments.append((chunk_start, chunk_end, stored))
            self._trim_locked()
            self._condition.notify_all()

    def _trim_locked(self) -> None:
        self._start_offset = max(0, self._next_offset - self._max_samples)

        while self._segments:
            segment_start, segment_end, segment = self._segments[0]
            if segment_end <= self._start_offset:
                self._segments.popleft()
                continue

            if segment_start < self._start_offset:
                trim = self._start_offset - segment_start
                self._segments[0] = (
                    self._start_offset,
                    segment_end,
                    segment[trim:],
                )
            break

    def wait_for_offset(self, target_end: int) -> int:
        with self._condition:
            while self._next_offset < target_end and not self._closed and self._error is None:
                self._condition.wait()

            if self._error is not None:
                raise RuntimeError("Recorder thread failed") from self._error

            return self._next_offset

    def get_samples(self, requested_start: int, requested_end: int) -> AudioSampleView:
        if requested_end < requested_start:
            raise ValueError("requested_end must be >= requested_start")

        with self._condition:
            actual_start = max(requested_start, self._start_offset)
            actual_end = min(requested_end, self._next_offset)

            if actual_end <= actual_start:
                return AudioSampleView(
                    requested_start=requested_start,
                    requested_end=requested_end,
                    actual_start=actual_start,
                    actual_end=actual_start,
                    samples=np.zeros(0, dtype=np.float32),
                )

            samples = np.zeros(actual_end - actual_start, dtype=np.float32)
            for segment_start, segment_end, segment in self._segments:
                if segment_end <= actual_start:
                    continue
                if segment_start >= actual_end:
                    break

                copy_start = max(actual_start, segment_start)
                copy_end = min(actual_end, segment_end)
                dest_start = copy_start - actual_start
                dest_end = copy_end - actual_start
                src_start = copy_start - segment_start
                src_end = copy_end - segment_start
                samples[dest_start:dest_end] = segment[src_start:src_end]

            return AudioSampleView(
                requested_start=requested_start,
                requested_end=requested_end,
                actual_start=actual_start,
                actual_end=actual_end,
                samples=samples,
            )

    def get_latest_samples(self, sample_num: int) -> AudioSampleView:
        if sample_num < 0:
            raise ValueError("sample_num must be >= 0")

        with self._condition:
            requested_end = self._next_offset
            requested_start = max(0, requested_end - sample_num)

        return self.get_samples(requested_start, requested_end)


@dataclass(frozen=True)
class DisplaySegment:
    start: float
    end: Optional[float]
    text: str


class DecodedTokenDisplayManager:
    _GREEN = "\x1b[32m"
    _YELLOW = "\x1b[33m"
    _RED = "\x1b[31m"
    _RESET = "\x1b[0m"
    _TIME_EPSILON = 1e-6

    def __init__(self, tokenizer: Tokenizer, sample_begin: int, precision: float):
        self._tokenizer = tokenizer
        self._sample_begin = sample_begin
        self._precision = precision
        self._live_line_count = 0
        self._last_live_lines: tuple[str, ...] = ()
        self._last_committed_end: Optional[float] = None

    def clear_live(self) -> None:
        if self._live_line_count == 0:
            return

        for _ in range(self._live_line_count):
            sys.stdout.write("\x1b[1A\r\x1b[2K")

        sys.stdout.flush()
        self._live_line_count = 0
        self._last_live_lines = ()

    def commit_fixed_tokens(self, tokens: Union[np.ndarray, Sequence[int]], window_start_sample: int) -> None:
        segments = self._filter_new_fixed_segments(
            self._build_segments(tokens, window_start_sample, include_provisional=False)
        )
        lines = tuple(self._format_segment(segment) for segment in segments)
        if not lines:
            return

        self.clear_live()
        for line in lines:
            print(line)

        self._last_committed_end = segments[-1].end

    def render_live_tokens(
        self,
        tokens: Union[np.ndarray, Sequence[int]],
        window_start_sample: int,
        *,
        color: str = "yellow",
    ) -> None:
        segments = self._filter_live_segments(
            self._build_segments(tokens, window_start_sample, include_provisional=True)
        )
        lines = tuple(self._format_segment(segment) for segment in segments)
        if not lines:
            self.clear_live()
            return

        if lines == self._last_live_lines:
            return

        color_prefix = {
            "green": self._GREEN,
            "yellow": self._YELLOW,
            "red": self._RED,
        }.get(color, self._YELLOW)

        self.clear_live()
        for line in lines:
            sys.stdout.write(f"{color_prefix}{line}{self._RESET}\n")

        sys.stdout.flush()
        self._live_line_count = len(lines)
        self._last_live_lines = lines

    def _filter_new_fixed_segments(self, segments: List[DisplaySegment]) -> List[DisplaySegment]:
        if self._last_committed_end is None:
            return segments

        return [
            segment
            for segment in segments
            if segment.end is not None and segment.end > self._last_committed_end + self._TIME_EPSILON
        ]

    def _filter_live_segments(self, segments: List[DisplaySegment]) -> List[DisplaySegment]:
        if self._last_committed_end is None:
            return segments

        filtered_segments: List[DisplaySegment] = []
        for segment in segments:
            if segment.end is None:
                if segment.start >= self._last_committed_end - self._TIME_EPSILON:
                    filtered_segments.append(segment)
                continue

            if segment.end <= self._last_committed_end + self._TIME_EPSILON:
                continue
            if segment.start < self._last_committed_end - self._TIME_EPSILON:
                continue
            filtered_segments.append(segment)

        return filtered_segments

    def _build_lines(
        self,
        tokens: Union[np.ndarray, Sequence[int]],
        window_start_sample: int,
        *,
        include_provisional: bool,
    ) -> List[str]:
        return [
            self._format_segment(segment)
            for segment in self._build_segments(
                tokens,
                window_start_sample,
                include_provisional=include_provisional,
            )
        ]

    def _build_segments(
        self,
        tokens: Union[np.ndarray, Sequence[int]],
        window_start_sample: int,
        *,
        include_provisional: bool,
    ) -> List[DisplaySegment]:
        token_array = np.asarray(tokens, dtype=np.int64)
        if token_array.ndim == 2:
            token_array = token_array[0]

        generated_tokens = [
            int(token)
            for token in token_array[self._sample_begin :]
            if int(token) != self._tokenizer.eot
        ]
        if not generated_tokens:
            return []

        base_time = window_start_sample / SAMPLE_RATE
        segments: List[DisplaySegment] = []
        current_start: Optional[float] = None
        current_text_tokens: List[int] = []

        for token in generated_tokens:
            if token >= self._tokenizer.timestamp_begin:
                timestamp_time = (token - self._tokenizer.timestamp_begin) * self._precision + base_time
                if current_start is None:
                    current_start = timestamp_time
                    continue

                text = self._tokenizer.decode(current_text_tokens).strip()
                segments.append(DisplaySegment(start=current_start, end=timestamp_time, text=text))
                current_start = None
                current_text_tokens = []
                continue

            if token < self._tokenizer.eot:
                current_text_tokens.append(token)

        if current_start is not None:
            if include_provisional:
                segments.append(
                    DisplaySegment(
                        start=current_start,
                        end=None,
                        text=self._tokenizer.decode(current_text_tokens).strip(),
                    )
                )

        if include_provisional:
            return [segment for segment in segments if segment.text or segment.end is None]

        return [segment for segment in segments if segment.end is not None and segment.text]

    @staticmethod
    def _format_segment(segment: DisplaySegment) -> str:
        if segment.end is None:
            prefix = f"[{format_timestamp(segment.start)} --> ...]"
        else:
            prefix = f"[{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}]"

        return prefix if not segment.text else f"{prefix} {segment.text}"


class LoopbackRecorder:
    def __init__(
        self,
        *,
        microphone,
        capture_sample_rate: int,
        capture_channels: int,
        block_size: int,
        exclusive_mode: bool,
        max_buffer_seconds: int,
    ):
        self.microphone = microphone
        self.capture_sample_rate = capture_sample_rate
        self.capture_channels = capture_channels
        self.block_size = block_size
        self.exclusive_mode = exclusive_mode
        self.buffer = AudioSampleBuffer(max_buffer_seconds * SAMPLE_RATE)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="whisper-loopback-recorder", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def join(self) -> None:
        self._thread.join()

    def get_time_unit_hz(self) -> int:
        return self.buffer.get_time_unit_hz()

    def wait_for_offset(self, target_end: int) -> int:
        return self.buffer.wait_for_offset(target_end)

    def get_samples(self, requested_start: int, requested_end: int) -> AudioSampleView:
        return self.buffer.get_samples(requested_start, requested_end)

    def get_latest_samples(self, sample_num: int) -> AudioSampleView:
        return self.buffer.get_latest_samples(sample_num)

    def _run(self) -> None:
        try:
            with self.microphone.recorder(
                samplerate=self.capture_sample_rate,
                channels=self.capture_channels,
                blocksize=self.block_size,
                exclusive_mode=self.exclusive_mode,
            ) as recorder:
                last_poll_time = time.perf_counter()
                idle_sleep_seconds = max(0.001, self.block_size / self.capture_sample_rate / 4)
                while not self._stop_event.is_set():
                    captured = recorder.record(numframes=None)
                    now = time.perf_counter()
                    elapsed_samples = max(
                        0,
                        round((now - last_poll_time) * SAMPLE_RATE),
                    )
                    last_poll_time = now

                    mono = _mix_to_mono(np.asarray(captured, dtype=np.float32))
                    resampled = _resample(mono, self.capture_sample_rate, SAMPLE_RATE)
                    if resampled.size > 0 and np.any(resampled):
                        gap_samples = max(0, elapsed_samples - resampled.shape[0])
                        self.buffer.append_chunk(resampled, leading_gap_samples=gap_samples)
                    else:
                        self.buffer.advance(max(elapsed_samples, resampled.shape[0]))
                        self._stop_event.wait(idle_sleep_seconds)
        except BaseException as exc:
            self.buffer.set_error(exc)
            return

        self.buffer.close()


def _resolve_checkpoint_path(model: str, model_dir: Optional[str]) -> str:
    if model in _MODELS:
        default_root = os.path.join(
            os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
            "whisper",
        )
        return _download(_MODELS[model], model_dir or default_root, False)

    if os.path.isfile(model):
        return model

    raise ValueError(f"Unknown model {model!r}; pass an official Whisper model name or a checkpoint path")


def _load_n_mels(model: str, model_dir: Optional[str], device: str) -> int:
    checkpoint_path = _resolve_checkpoint_path(model, model_dir)
    with open(checkpoint_path, "rb") as handle:
        checkpoint = torch.load(handle, map_location=device, weights_only=True)
    return int(checkpoint["dims"]["n_mels"])


def _list_devices() -> None:
    print("Speakers:")
    for speaker in sc.all_speakers():
        print(f"  {speaker.name} ({speaker.channels} channels)")

    print("Loopback inputs:")
    loopbacks = [
        microphone
        for microphone in sc.all_microphones(include_loopback=True)
        if getattr(microphone, "isloopback", False)
    ]
    if not loopbacks:
        print("  none")
        return

    for microphone in loopbacks:
        print(f"  {microphone.name} ({microphone.channels} channels)")


def _resolve_loopback_device(loopback_device: Optional[str]):
    if loopback_device:
        return sc.get_microphone(loopback_device, include_loopback=True)

    default_speaker = sc.default_speaker()
    try:
        return sc.get_microphone(default_speaker.name, include_loopback=True)
    except Exception:
        pass

    loopbacks = [
        microphone
        for microphone in sc.all_microphones(include_loopback=True)
        if getattr(microphone, "isloopback", False)
    ]
    if not loopbacks:
        raise RuntimeError("No loopback capture devices found; run with --list_devices first")

    if len(loopbacks) > 1:
        warnings.warn(
            "Default speaker did not map cleanly to a loopback input; using the first loopback device."
        )
    return loopbacks[0]


def _mix_to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    return audio.mean(axis=1).astype(np.float32, copy=False)


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    target_length = max(1, round(audio.shape[0] * target_rate / source_rate))
    source_positions = np.arange(audio.shape[0], dtype=np.float64)
    target_positions = np.linspace(0, audio.shape[0] - 1, num=target_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, audio).astype(np.float32, copy=False)


def run_realtime_mel(args: argparse.Namespace) -> None:
    n_mels = _load_n_mels(args.model, args.model_dir, args.device)
    loopback = _resolve_loopback_device(args.loopback_device)
    channel_count = min(args.capture_channels, loopback.channels)
    if channel_count < 1:
        raise RuntimeError(f"Loopback device {loopback.name!r} has no readable channels")

    if os.name == "nt" and channel_count == 1:
        warnings.warn("WASAPI loopback is more reliable with at least 2 channels")

    recorder = LoopbackRecorder(
        microphone=loopback,
        capture_sample_rate=args.capture_sample_rate,
        capture_channels=channel_count,
        block_size=args.block_size,
        exclusive_mode=args.exclusive_mode,
        max_buffer_seconds=args.max_buffer_seconds,
    )
    recorder.start()

    recorder.wait_for_offset(10 * SAMPLE_RATE)

    time_unit_hz = recorder.get_time_unit_hz()
    request_window = max(1, round(args.window_seconds * time_unit_hz))
    request_step = max(1, round(args.step_seconds * time_unit_hz))
    request_start = 0

    print(
        f"[startup] device={loopback.name!r} capture_rate={args.capture_sample_rate} "
        f"buffer_seconds={args.max_buffer_seconds} time_unit_hz={time_unit_hz} n_mels={n_mels}"
    )

    dtype = torch.float16 if args.fp16 else torch.float32

    from . import load_model

    device = args.device
    model: Whisper = load_model(args.model, device=args.device, download_root=args.model_dir)
    task = args.task
    language = args.language or "en"

    tokenizer = get_tokenizer(
        model.is_multilingual,
        num_languages=model.num_languages,
        language=language,
        task=task,
    )
    # recorder.wait_for_offset(N_SAMPLES / 5)

    reencode_interval = 1.5
    tolerable_delay = 3
    request_window = N_SAMPLES
    sample_begin = len(tokenizer.sot_sequence)
    precision = CHUNK_LENGTH / model.dims.n_audio_ctx
    display_manager = DecodedTokenDisplayManager(tokenizer, sample_begin, precision)

    beam_size = 5

    def get_window(delay: float) -> float:
        if delay > tolerable_delay:
            return int(tolerable_delay * SAMPLE_RATE)
        else:
            return request_window
    try:
        previous_tokens:np.ndarray = None
        
        # all_tokens = torch.tensor(list(tokenizer.sot_sequence)).repeat([beam_size, 1]).to(device)
        
        previous_audio_view:AudioSampleView|None = None
        while True:
            display_manager.clear_live()
            start_time = time.time()
            current_delay = 0.0
            audio_view:AudioSampleView = recorder.get_latest_samples(request_window)
            if previous_audio_view is not None:
                audio_view = audio_view.get_from(previous_audio_view.actual_start)
            if isinstance(previous_tokens, np.ndarray):
                timestamp_tokens = previous_tokens[previous_tokens >= tokenizer.timestamp_begin]
                if timestamp_tokens.shape[0] > 0:
                    displayed_sample_time = (np.max(timestamp_tokens - tokenizer.timestamp_begin) * precision) * SAMPLE_RATE + previous_audio_view.actual_start
                    max_possible_delay = (audio_view.actual_end - displayed_sample_time) / SAMPLE_RATE
                    current_delay = float(max_possible_delay)
                    # print(f"Delay: {max_possible_delay}")
                    window = get_window(max_possible_delay)
                    audio_view = audio_view.get_latest_samples(window)

            if isinstance(previous_tokens, np.ndarray):
                if previous_audio_view.actual_start == audio_view.actual_start and previous_audio_view.actual_end < audio_view.actual_end:
                    is_last_token_eot = (previous_tokens[:, -1] == tokenizer.eot).item()
                    if is_last_token_eot:
                        all_tokens = torch.tensor(previous_tokens[:,:-1])
                    else:
                        all_tokens = torch.tensor(previous_tokens)
                else:
                    is_last_token_eot = (previous_tokens[:, -1] == tokenizer.eot).item()
                    if is_last_token_eot:
                        all_tokens = previous_tokens[:,:-1]
                    else:
                        all_tokens = np.array(previous_tokens)
                    timestamp_tokens = all_tokens >= tokenizer.timestamp_begin
                    timestamp_token_indices = np.where(timestamp_tokens)

                    timestamps_in_sec_relative_to_sequence_start = (all_tokens[timestamp_tokens]-tokenizer.timestamp_begin) * precision
                    start_timestamps_in_sec_relative_to_sequence_start = timestamps_in_sec_relative_to_sequence_start[0::2]
                    end_timestamps_in_sec_relative_to_sequence_start = timestamps_in_sec_relative_to_sequence_start[1::2]

                    start_timestamps_in_samples = (start_timestamps_in_sec_relative_to_sequence_start * SAMPLE_RATE + previous_audio_view.actual_start).astype(np.int64)
                     
                    keep_scale = 0.5
                    keep_scale_t = (audio_view.actual_end + audio_view.actual_start) * keep_scale
                    vvv = (start_timestamps_in_samples - keep_scale_t).astype(np.int64)

                    if ((start_timestamps_in_samples <= audio_view.actual_end) & (start_timestamps_in_samples >= audio_view.actual_start)).any().item():
                    
                        vvv[(start_timestamps_in_samples > audio_view.actual_end) | (start_timestamps_in_samples < audio_view.actual_start)] = np.iinfo(np.int32).max

                        new_start_token_indice = timestamp_token_indices[1][np.argmin(np.abs(start_timestamps_in_samples - keep_scale_t))*2]
                        fixed_tokens = all_tokens[:, :new_start_token_indice]
                        display_manager.commit_fixed_tokens(fixed_tokens, previous_audio_view.actual_start)
                        start_timestamp_offset = all_tokens[:, new_start_token_indice] - tokenizer.timestamp_begin

                        new_all_tokens = np.tile(np.array(list(tokenizer.sot_sequence)), [all_tokens.shape[0],1])
                        new_all_tokens = np.concatenate([new_all_tokens, all_tokens[:, new_start_token_indice:]], axis=-1)
                        offseted_timestamps = new_all_tokens[(new_all_tokens >= tokenizer.timestamp_begin)] - start_timestamp_offset
                        new_all_tokens[(new_all_tokens >= tokenizer.timestamp_begin)] = offseted_timestamps

                        new_audio_view_start = (start_timestamp_offset * precision * SAMPLE_RATE).astype(np.int64).item() + previous_audio_view.actual_start
                        audio_view = audio_view.get_from(new_audio_view_start)
                        
                    else:
                        display_manager.commit_fixed_tokens(all_tokens, previous_audio_view.actual_start)
                        new_all_tokens = np.tile(np.array(list(tokenizer.sot_sequence)), [all_tokens.shape[0],1])
                    all_tokens = torch.tensor(new_all_tokens)
                    all_tokens = all_tokens.repeat([beam_size, 1])
            else:
                all_tokens = torch.tensor(list(tokenizer.sot_sequence)).repeat([beam_size, 1])

            mel_input = pad_or_trim(audio_view.samples, length=N_SAMPLES)
            mel = log_mel_spectrogram(mel_input, n_mels=n_mels).to(device)
            if dtype == torch.float16:
                mel = mel.half()
            mel = mel.unsqueeze(0)
            
            with torch.no_grad():
                before = time.time()
                audio_features = model.encoder(mel)
                encoder_time_span = time.time() - before
                # print(f"Encoder time took: {encoder_time_span}")

            sample_len = model.dims.n_text_ctx
            kv_cache, hooks = model.install_kv_cache_hooks()

            def _get_suppress_tokens() -> Tuple[int]:
                suppress_tokens = "-1"

                if isinstance(suppress_tokens, str):
                    suppress_tokens = [int(t) for t in suppress_tokens.split(",")]

                if -1 in suppress_tokens:
                    suppress_tokens = [t for t in suppress_tokens if t >= 0]
                    suppress_tokens.extend(tokenizer.non_speech_tokens)
                elif suppress_tokens is None or len(suppress_tokens) == 0:
                    suppress_tokens = []  # interpret empty string as an empty list
                else:
                    assert isinstance(suppress_tokens, list), "suppress_tokens must be a list"

                suppress_tokens.extend(
                    [
                        tokenizer.transcribe,
                        tokenizer.translate,
                        tokenizer.sot,
                        tokenizer.sot_prev,
                        tokenizer.sot_lm,
                    ]
                )
                if tokenizer.no_speech is not None:
                    # no-speech probability is collected separately
                    suppress_tokens.append(tokenizer.no_speech)
                return tuple(sorted(set(suppress_tokens)))

            logit_filters = []
            logit_filters.append(SuppressBlank(tokenizer, sample_begin))
            logit_filters.append(SuppressTokens(_get_suppress_tokens()))
            max_initial_timestamp_index = None
            max_initial_timestamp = 1.0
            max_initial_timestamp_index = round(max_initial_timestamp / precision)
            logit_filters.append(
                ApplyTimestampRules(
                    tokenizer, sample_begin, max_initial_timestamp_index
                )
            )

            # print("Start decoding...")

            finished_sequences: Dict[Tuple[int, ...], float] = {}
            finished_no_speech_probs: Dict[Tuple[int, ...], float] = {}
            sum_logprobs: torch.Tensor = torch.zeros(all_tokens.shape[0], device=audio_features.device)
            no_speech_probs = [np.nan] * all_tokens.shape[0]

            logprob_threshold = -1.0
            no_speech_threshold = 0.6
            # compression_ratio_threshold = 2.4
            compression_ratio_threshold = 2.4

            def normalized_sequence_score(sequence: Sequence[int], sum_logprob: float) -> float:
                generated_token_count = max(1, len(sequence) - sample_begin)
                return sum_logprob / generated_token_count

            for step_index in range(sample_len):
                sample_start = time.perf_counter()
                stage_timings: Dict[str, float] = {}

                stage_start = time.perf_counter()
                if step_index == 0:
                    input_token = all_tokens
                else:
                    input_token = all_tokens[:, -1:]
                stage_timings["prepare_input"] = time.perf_counter() - stage_start

                stage_start = time.perf_counter()
                input_token = input_token.to(device)
                stage_timings["input_to_device"] = time.perf_counter() - stage_start

                with torch.no_grad():
                    _synchronize_device(device)
                    before_decode = time.perf_counter()
                    logits = model.decoder(input_token, audio_features, kv_cache) # 1st run without full token, and no token th
                    _synchronize_device(device)
                    decoder_time_span = time.perf_counter() - before_decode
                stage_timings["decoder"] = decoder_time_span

                stage_start = time.perf_counter()
                if step_index == 0 and tokenizer.no_speech is not None:
                    sot_index = list(tokenizer.sot_sequence).index(tokenizer.sot)
                    probs_at_sot = logits[:, sot_index, :].float().softmax(dim=-1)
                    no_speech_probs = probs_at_sot[:, tokenizer.no_speech].tolist()
                    pass
                if step_index == 0:
                    logits = logits[:, -1, :]
                else:
                    logits = logits[:,-1,:]
                stage_timings["select_logits"] = time.perf_counter() - stage_start

                stage_start = time.perf_counter()

                logits = logits.cpu()
                token_history = all_tokens.cpu()

                stage_timings["copy_to_cpu"] = time.perf_counter() - stage_start
                stage_start = time.perf_counter()
                for logit_filter in logit_filters:
                    filter_stage_start = time.perf_counter()
                    logit_filter.apply(logits, token_history)
                    stage_timings[f"filter_{type(logit_filter).__name__}"] = time.perf_counter() - filter_stage_start
                stage_timings["logit_filters"] = time.perf_counter() - stage_start

                def rearrange_kv_cache(source_indices):
                    key_modules = [block.attn.key for block in model.decoder.blocks]
                    value_modules = [block.attn.value for block in model.decoder.blocks]
                    kv_modules = key_modules + value_modules
                    if source_indices != list(range(len(source_indices))):
                        for module in kv_modules:
                            # update the key/value cache to contain the selected sequences
                            kv_cache[module] = kv_cache[module][source_indices].detach()
                
                def beam_update(tokens: torch.Tensor, logits: torch.Tensor, sum_logprobs: torch.Tensor, no_speech_probs: List[float]):
                    nonlocal finished_sequences, finished_no_speech_probs
                    
                    patience = 1.0
                    max_candidates: int = round(beam_size * patience)
                    
                    import torch.nn.functional as F
                    logprobs = F.log_softmax(logits.float(), dim=-1)
                    scores, sources, newly_finished = {}, {}, {}
                    next_tokens = []
                    source_indices = []
                    next_sequence_lens = []

                    # STEP 1: calculate the cumulative log probabilities for possible candidates
                    for beam_index in range(tokens.shape[0]):
                        prefix = tokens[beam_index].tolist()
                        for logprob, token in zip(*logprobs[beam_index].topk(beam_size + 1)):
                            new_logprob = (sum_logprobs[beam_index] + logprob).item()
                            sequence = tuple(prefix + [token.item()])
                            scores[sequence] = new_logprob
                            sources[sequence] = beam_index

                    for sequence in sorted(scores, key=scores.get, reverse=True):
                        if sequence[-1] == tokenizer.eot:
                            newly_finished[sequence] = scores[sequence]
                            continue

                        next_tokens.append(sequence)
                        source_indices.append(sources[sequence])
                        next_sequence_lens.append(len(sequence))
                        if len(next_tokens) == beam_size:
                            break

                    if next_tokens:
                        tokens = torch.tensor(next_tokens, device=tokens.device)
                        rearrange_kv_cache(source_indices)
                        sum_logprobs = torch.tensor(
                            [scores[sequence] for sequence in next_tokens],
                            device=sum_logprobs.device,
                        )
                        no_speech_probs = [no_speech_probs[sources[sequence]] for sequence in next_tokens]

                    for seq in sorted(newly_finished, key=newly_finished.get, reverse=True):
                        if len(finished_sequences) >= max_candidates:
                            break
                        finished_sequences[seq] = newly_finished[seq]
                        finished_no_speech_probs[seq] = no_speech_probs[sources[seq]]

                    completed = len(finished_sequences) >= max_candidates or not next_tokens

                    return tokens, sum_logprobs, no_speech_probs, completed
                
                before_beam_update = time.perf_counter()
                all_tokens, sum_logprobs, no_speech_probs, enough_beam_completed = beam_update(all_tokens, logits, sum_logprobs, no_speech_probs)
                stage_timings["beam_update"] = time.perf_counter() - before_beam_update

                interval = time.time() - start_time

                before_display_time = time.perf_counter()

                stage_start = time.perf_counter()
                candidate_sequences = {}
                candidate_no_speech_probs: Dict[Tuple[int, ...], float] = {}
                

                for sequence, score in finished_sequences.items():
                    candidate_sequences[sequence] = normalized_sequence_score(sequence, score)
                    candidate_no_speech_probs[sequence] = finished_no_speech_probs.get(sequence, np.nan)
                
                normalized_running_scores = sum_logprobs.cpu().numpy()
                all_tokens_numpy = all_tokens.cpu().numpy()
                candidate_size = 5
                for candidate_index in range(all_tokens.shape[0]):
                    if len(candidate_sequences) >= candidate_size:
                        break
                    sequence = tuple(all_tokens_numpy[candidate_index].tolist())
                    score = normalized_sequence_score(sequence, normalized_running_scores[candidate_index])
                    candidate_sequences[sequence] = score
                    candidate_no_speech_probs[sequence] = no_speech_probs[candidate_index]
                stage_timings["candidate_collection"] = time.perf_counter() - stage_start

                stage_start = time.perf_counter()
                sorted_candidates = sorted(candidate_sequences, key=candidate_sequences.get, reverse=True)
                texts: List[str] = [tokenizer.decode(t).strip() for t in sorted_candidates]
                stage_timings["decode_candidates"] = time.perf_counter() - stage_start

                stage_start = time.perf_counter()
                no_one_pass_compress_rate_test = True
                compression_ratios = [compression_ratio(text) for text in texts]
                compress_rate_pass_index = 0
                for compress_rate_pass_index, cr in enumerate(compression_ratios):
                    if cr > compression_ratio_threshold:
                        continue
                    else:
                        no_one_pass_compress_rate_test = False
                        break
                stage_timings["compression_filter"] = time.perf_counter() - stage_start

                selected_sequence = sorted_candidates[compress_rate_pass_index]
                selected_score = candidate_sequences[selected_sequence]
                selected_no_speech_prob = candidate_no_speech_probs.get(selected_sequence, np.nan)
                silence_rejection = (
                    not np.isnan(selected_no_speech_prob)
                    and selected_no_speech_prob > no_speech_threshold
                    and selected_score <= logprob_threshold
                )

                should_skip = no_one_pass_compress_rate_test or silence_rejection
                
                if not should_skip:
                    subtitle_color = "red" if current_delay > tolerable_delay else "green"
                    display_manager.render_live_tokens(selected_sequence, audio_view.actual_start, color=subtitle_color)
                else:
                    display_manager.clear_live()
                
                stage_timings["display"] = time.perf_counter() - before_display_time
                stage_timings["total"] = time.perf_counter() - sample_start
                stage_timings["phase"] = 0.0 if step_index == 0 else 1.0
                stage_summary = " ".join(
                    f"{name}={duration:.6f}"
                    for name, duration in stage_timings.items()
                    if name != "phase"
                )
                phase_name = "first_token" if step_index == 0 else "next_token"
                # print(f"[timing] step={step_index} phase={phase_name} {stage_summary}")
                # print(f"Display took: {stage_timings['display']}")

                if enough_beam_completed:
                    break

                if (interval >= reencode_interval):
                    break


            if not should_skip:
                previous_tokens = np.array(sorted_candidates[compress_rate_pass_index]).reshape(1,-1)
                previous_audio_view = audio_view

            if should_skip:
                display_manager.clear_live()
                # print("------SSSSSKKKKIIIIPPP------")


            for hook in hooks:
                hook.remove()
            
    finally:
        recorder.stop()
        recorder.join()
        
    


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Record loopback audio on a worker thread and retrieve 0-based audio ranges for mel conversion",
    )
    parser.add_argument("--model", type=str, default="turbo")
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="device used only for reading checkpoint metadata",
    )
    parser.add_argument("--list_devices", action="store_true")
    parser.add_argument("--loopback_device", type=str, default=None)
    parser.add_argument("--capture_sample_rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--capture_channels", type=int, default=2)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--step_seconds", type=float, default=1.0)
    parser.add_argument("--window_seconds", type=float, default=CHUNK_LENGTH)
    parser.add_argument("--max_buffer_seconds", type=int, default=120)
    parser.add_argument("--exclusive_mode", action="store_true")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--fp16", type=str2bool, default=True, help="whether to perform inference in fp16; True by default")
    parser.add_argument("--task", type=str, default="transcribe", choices=["transcribe", "translate"], help="whether to perform X->X speech recognition ('transcribe') or X->English translation ('translate')")
    parser.add_argument("--language", type=str, default=None, choices=sorted(LANGUAGES.keys()) + sorted([k.title() for k in TO_LANGUAGE_CODE.keys()]), help="language spoken in the audio, specify None to perform language detection")
    return parser


def cli() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.capture_sample_rate <= 0:
        parser.error("--capture_sample_rate must be greater than 0")
    if args.capture_channels <= 0:
        parser.error("--capture_channels must be greater than 0")
    if args.block_size <= 0:
        parser.error("--block_size must be greater than 0")
    if args.step_seconds <= 0:
        parser.error("--step_seconds must be greater than 0")
    if args.window_seconds <= 0 or args.window_seconds > CHUNK_LENGTH:
        parser.error(f"--window_seconds must be in the range (0, {CHUNK_LENGTH}]")
    if args.max_buffer_seconds <= 0:
        parser.error("--max_buffer_seconds must be greater than 0")

    if args.list_devices:
        _list_devices()
        return

    try:
        run_realtime_mel(args)
    except KeyboardInterrupt:
        print("[shutdown] stopped")


if __name__ == "__main__":
    cli()
