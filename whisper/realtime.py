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

from . import _MODELS, _download
from .audio import CHUNK_LENGTH, N_SAMPLES, SAMPLE_RATE, log_mel_spectrogram, pad_or_trim


_NUMPY_FROMSTRING = np.fromstring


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


_patch_soundcard_numpy()


@dataclass(frozen=True)
class AudioSampleView:
    requested_start: int
    requested_end: int
    actual_start: int
    actual_end: int
    samples: np.ndarray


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

    step_index = 0
    try:
        while True:
            requested_end = request_start + request_window
            recorder.wait_for_offset(requested_end)
            audio_view = recorder.get_samples(request_start, requested_end)

            mel_input = pad_or_trim(audio_view.samples, length=N_SAMPLES)
            mel = log_mel_spectrogram(mel_input, n_mels=n_mels)
            rms = (
                float(np.sqrt(np.mean(np.square(audio_view.samples))))
                if audio_view.samples.size
                else 0.0
            )

            step_index += 1
            print(
                f"[mel] step={step_index} "
                f"requested=[{audio_view.requested_start},{audio_view.requested_end}) "
                f"actual=[{audio_view.actual_start},{audio_view.actual_end}) "
                f"time_unit_hz={time_unit_hz} rms={rms:.5f} mel_shape={tuple(mel.shape)}"
            )

            request_start += request_step
            if args.max_steps is not None and step_index >= args.max_steps:
                break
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
