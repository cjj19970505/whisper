import argparse
import json
import os
import warnings
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from typing import Callable
from urllib.parse import urlparse

import numpy as np
import torch

from . import available_models, load_model
from .decoding import DecodingOptions
from .serving import (
    EMBED_AUDIO_PATH,
    DECODE_PATH,
    DETECT_LANGUAGE_PATH,
    HEALTH_PATH,
    LOGITS_PATH,
    MODEL_INFO_PATH,
    decode_array_bundle,
    decode_json_payload,
    decode_npz_payload,
    encode_array_bundle,
    encode_npz_payload,
    numpy_to_tensor,
    pack_token_sequences,
)
from .tokenizer import get_tokenizer
from .utils import str2bool


def _valid_model_name(name: str) -> str:
    if name in available_models() or os.path.exists(name):
        return name
    raise ValueError(
        f"model should be one of {available_models()} or path to a model checkpoint"
    )


class WhisperServer:
    def __init__(self, model_name: str, model_dir: str, device: str, fp16: bool):
        self.model = load_model(model_name, device=device, download_root=model_dir)
        if self.model.device.type == "cpu":
            if fp16:
                warnings.warn("FP16 is not supported on a CPU Whisper server; using FP32 instead")
            self.fp16 = False
        else:
            self.fp16 = bool(fp16)

        if self.fp16:
            self.model = self.model.half()
            self.input_dtype = torch.float16
        else:
            self.model = self.model.float()
            self.input_dtype = torch.float32

        self.model.eval()
        self.tokenizer = get_tokenizer(
            self.model.is_multilingual,
            num_languages=self.model.num_languages,
        )
        self.lock = Lock()

    def model_info(self) -> dict:
        return {
            "dims": asdict(self.model.dims),
            "device": str(self.model.device),
            "supports_fp16": self.fp16,
            "input_dtype": str(self.input_dtype).removeprefix("torch."),
        }

    def _decode_mel(self, request: dict[str, np.ndarray]) -> torch.Tensor:
        mel = numpy_to_tensor(request["mel"], self.model.device)
        if mel.dtype != self.input_dtype:
            expected = str(self.input_dtype).removeprefix("torch.")
            actual = str(mel.dtype).removeprefix("torch.")
            raise ValueError(
                f"server expects mel/input features with dtype {expected}, received {actual}"
            )
        return mel

    def detect_language(self, payload: bytes) -> bytes:
        request = decode_npz_payload(payload)
        mel = self._decode_mel(request)
        single = mel.ndim == 2

        with self.lock:
            language_tokens, language_probs = self.model.detect_language(mel)

        if single:
            language_tokens = language_tokens.unsqueeze(0)
            language_probs = [language_probs]

        language_codes = np.asarray(self.tokenizer.all_language_codes)
        language_probs_matrix = np.asarray(
            [
                [probs[language_code] for language_code in self.tokenizer.all_language_codes]
                for probs in language_probs
            ],
            dtype=np.float64,
        )

        return encode_npz_payload(
            single=np.asarray(single, dtype=np.bool_),
            language_tokens=language_tokens.detach().cpu().numpy().astype(np.int64),
            language_codes=language_codes,
            language_probs=language_probs_matrix,
        )

    def embed_audio(self, payload: bytes) -> bytes:
        request = decode_array_bundle(payload)
        mel = self._decode_mel(request)

        with self.lock:
            audio_features = self.model.embed_audio(mel)

        return encode_array_bundle(
            audio_features=audio_features.detach().cpu().contiguous().numpy()
        )

    def logits(self, payload: bytes) -> bytes:
        request = decode_array_bundle(payload)
        tokens = numpy_to_tensor(request["tokens"], self.model.device)
        if tokens.dtype != torch.int64:
            raise ValueError("server expects tokens with dtype int64")
        audio_features = numpy_to_tensor(request["audio_features"], self.model.device)
        if audio_features.dtype != self.input_dtype:
            expected = str(self.input_dtype).removeprefix("torch.")
            actual = str(audio_features.dtype).removeprefix("torch.")
            raise ValueError(
                f"server expects audio_features with dtype {expected}, received {actual}"
            )

        with self.lock:
            logits = self.model.logits(tokens, audio_features)

        return encode_array_bundle(logits=logits.detach().cpu().contiguous().numpy())

    def decode(self, payload: bytes) -> bytes:
        request = decode_npz_payload(payload)
        mel = self._decode_mel(request)
        options = DecodingOptions(**decode_json_payload(request["options_json"]))
        single = mel.ndim == 2

        with self.lock:
            result = self.model.decode(mel, options)

        results = [result] if single else result
        token_lengths, tokens_flat = pack_token_sequences([item.tokens for item in results])

        return encode_npz_payload(
            single=np.asarray(single, dtype=np.bool_),
            languages=np.asarray([item.language for item in results]),
            texts=np.asarray([item.text for item in results]),
            token_lengths=token_lengths,
            tokens_flat=tokens_flat,
            avg_logprob=np.asarray([item.avg_logprob for item in results], dtype=np.float64),
            no_speech_prob=np.asarray([item.no_speech_prob for item in results], dtype=np.float64),
            temperature=np.asarray([item.temperature for item in results], dtype=np.float64),
            compression_ratio=np.asarray([item.compression_ratio for item in results], dtype=np.float64),
        )


def _make_handler(app: WhisperServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length)

        def _write_json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _write_binary(self, status: HTTPStatus, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _dispatch(self, handler: Callable[[], None]) -> None:
            try:
                handler()
            except Exception as exc:
                self._write_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": type(exc).__name__, "message": str(exc)},
                )

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == HEALTH_PATH:
                self._dispatch(lambda: self._write_json(HTTPStatus.OK, {"status": "ok"}))
                return
            if path == MODEL_INFO_PATH:
                self._dispatch(lambda: self._write_json(HTTPStatus.OK, app.model_info()))
                return
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "NotFound", "message": f"unknown path: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == EMBED_AUDIO_PATH:
                self._dispatch(
                    lambda: self._write_binary(HTTPStatus.OK, app.embed_audio(self._read_body()))
                )
                return
            if path == LOGITS_PATH:
                self._dispatch(
                    lambda: self._write_binary(HTTPStatus.OK, app.logits(self._read_body()))
                )
                return
            if path == DETECT_LANGUAGE_PATH:
                self._dispatch(
                    lambda: self._write_binary(HTTPStatus.OK, app.detect_language(self._read_body()))
                )
                return
            if path == DECODE_PATH:
                self._dispatch(
                    lambda: self._write_binary(HTTPStatus.OK, app.decode(self._read_body()))
                )
                return
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "NotFound", "message": f"unknown path: {path}"})

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def cli() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run a binary REST server around Whisper model inference.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="host interface to bind")
    parser.add_argument("--port", type=int, default=8080, help="port to bind")
    parser.add_argument("--model", default="turbo", type=_valid_model_name, help="name of the Whisper model to serve")
    parser.add_argument("--model_dir", type=str, default=None, help="the path to save model files; uses ~/.cache/whisper by default")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="device to use for PyTorch inference")
    parser.add_argument("--fp16", type=str2bool, default=True, help="create the served model in fp16; disable this to keep model weights and inputs in fp32")
    parser.add_argument("--threads", type=int, default=0, help="number of CPU threads for PyTorch when serving on CPU")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    app = WhisperServer(args.model, args.model_dir, args.device, args.fp16)
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(app))
    print(f"Whisper model server listening on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    cli()