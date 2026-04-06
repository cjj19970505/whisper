import argparse
import os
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
from typing import TYPE_CHECKING, List, Optional, Tuple, Union
from .utils import (
    exact_div,
    format_timestamp,
    get_end,
    get_writer,
    make_safe,
    optional_float,
    optional_int,
    str2bool,
)
from .decoding import DecodingOptions, DecodingResult, SuppressBlank, SuppressTokens, ApplyTimestampRules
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
    tolerable_delay = 1.0
    def delay_to_window(delay: float) -> float:
        if delay > tolerable_delay:
            return tolerable_delay
        else:
            return request_window
    try:
        previous_tokens:np.ndarray = None
        all_tokens = torch.tensor(list(tokenizer.sot_sequence)).repeat([1, 1]).to(device)
        
        previous_audio_view:AudioSampleView|None = None
        request_window = N_SAMPLES
        while True:
            start_time = time.time()

            audio_view:AudioSampleView = recorder.get_latest_samples(request_window)
            if isinstance(previous_tokens, np.ndarray):
                timestamp_tokens = previous_tokens[previous_tokens >= tokenizer.timestamp_begin]
                if timestamp_tokens.shape[0] > 0:
                    displayed_sample_time = (np.max(timestamp_tokens - tokenizer.timestamp_begin) * precision) * SAMPLE_RATE + previous_audio_view.actual_start
                    max_possible_delay = (audio_view.actual_end - displayed_sample_time) / SAMPLE_RATE
                    print(f"Delay: {max_possible_delay}")
                    window = delay_to_window(max_possible_delay)
                    audio_view = audio_view.get_latest_samples(int(window * SAMPLE_RATE))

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
                    precision = CHUNK_LENGTH / model.dims.n_audio_ctx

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
                        start_timestamp_offset = all_tokens[:, new_start_token_indice] - tokenizer.timestamp_begin

                        new_all_tokens = np.tile(np.array(list(tokenizer.sot_sequence)), [all_tokens.shape[0],1])
                        new_all_tokens = np.concatenate([new_all_tokens, all_tokens[:, new_start_token_indice:]], axis=-1)
                        offseted_timestamps = new_all_tokens[(new_all_tokens >= tokenizer.timestamp_begin)] - start_timestamp_offset
                        new_all_tokens[(new_all_tokens >= tokenizer.timestamp_begin)] = offseted_timestamps

                        new_audio_view_start = (start_timestamp_offset * precision * SAMPLE_RATE).astype(np.int64).item() + previous_audio_view.actual_start
                        audio_view = audio_view.get_from(new_audio_view_start)
                        
                    else:
                        new_all_tokens = np.tile(np.array(list(tokenizer.sot_sequence)), [all_tokens.shape[0],1])
                    all_tokens = torch.tensor(new_all_tokens)
            else:
                all_tokens = torch.tensor(list(tokenizer.sot_sequence)).repeat([1, 1])

            all_tokens = all_tokens.to(device)

            mel_input = pad_or_trim(audio_view.samples, length=N_SAMPLES)
            mel = log_mel_spectrogram(mel_input, n_mels=n_mels).to(device)
            if dtype == torch.float16:
                mel = mel.half()
            mel = mel.unsqueeze(0)
            
            with torch.no_grad():
                before = time.time()
                audio_features = model.encoder(mel)
                encoder_time_span = time.time() - before
                print(f"Encoder time took: {encoder_time_span}")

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

            sample_begin = len(tokenizer.sot_sequence)
            logit_filters = []
            logit_filters.append(SuppressBlank(tokenizer, sample_begin))
            logit_filters.append(SuppressTokens(_get_suppress_tokens()))
            precision = CHUNK_LENGTH / model.dims.n_audio_ctx  # usually 0.02 seconds
            max_initial_timestamp_index = None
            max_initial_timestamp = 1.0
            max_initial_timestamp_index = round(max_initial_timestamp / precision)
            logit_filters.append(
                ApplyTimestampRules(
                    tokenizer, sample_begin, max_initial_timestamp_index
                )
            )

            print("Start decoding...")
            for i in range(sample_len):
                if i == 0:
                    input_token = all_tokens
                else:
                    input_token = all_tokens[:, -1:]

                with torch.no_grad():
                    before = time.time()
                    logits = model.decoder(input_token, audio_features, kv_cache) # 1st run without full token, and no token th
                    decoder_time_span = time.time() - before
                logits = logits[:, -1]

                for logit_filter in logit_filters:
                    logit_filter.apply(logits, input_token)

                token = torch.argmax(logits, dim=-1, keepdim=True)
                all_tokens = torch.concat([all_tokens, token], dim=-1)

                decoded_token_batches = [tokenizer.decode_with_timestamps(token_batch) for token_batch in all_tokens.tolist()]

                for batch in decoded_token_batches:
                    print(f"({decoder_time_span}){batch}")

                any_sequence_ended = (all_tokens[:, -1] == tokenizer.eot).any().sum().item() > 0
                interval = time.time() - start_time
                if any_sequence_ended:
                    break

                if (interval >= reencode_interval):
                    
                    new_audio_view = recorder.get_latest_samples(request_window)

                    thread_hold = 1e-3
                    if new_audio_view.actual_start < audio_view.actual_end:
                        if np.max(np.abs(new_audio_view.samples[(audio_view.actual_end - new_audio_view.actual_start) :])).item() < thread_hold:
                            print("No sound, Waiting....")
                        else:
                            break

            previous_audio_view = audio_view
            previous_tokens = all_tokens.cpu().numpy()
            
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
