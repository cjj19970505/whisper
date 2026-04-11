import json
import urllib.error
import urllib.request
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from .decoding import FullSequenceInference, decode as decode_function
from .decoding import detect_language as detect_language_function
from .model import ModelDimensions
from .serving import (
    EMBED_AUDIO_PATH,
    LOGITS_PATH,
    MODEL_INFO_PATH,
    REARRANGE_KV_CACHE_PATH,
    decode_array_bundle,
    encode_array_bundle,
    normalize_endpoint,
    tensor_to_numpy,
)


def _read_response(response) -> bytes:
    return response.read()


def _request_bytes(
    endpoint: str,
    path: str,
    *,
    method: str,
    payload: Optional[bytes] = None,
    timeout: float = 300.0,
) -> bytes:
    request = urllib.request.Request(
        f"{endpoint}{path}",
        data=payload,
        method=method,
        headers={"Content-Type": "application/octet-stream"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _read_response(response)
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"remote whisper request failed with HTTP {exc.code}: {details}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"failed to reach remote whisper endpoint {endpoint} within {timeout:.1f}s: {exc}"
        ) from exc


def _request_json(endpoint: str, path: str, *, timeout: float = 30.0) -> dict:
    payload = _request_bytes(endpoint, path, method="GET", timeout=timeout)
    return json.loads(payload.decode("utf-8"))


class RemoteKvCacheInference(FullSequenceInference):
    def rearrange_kv_cache(self, source_indices) -> None:
        _request_bytes(
            self.model.endpoint,
            REARRANGE_KV_CACHE_PATH,
            method="POST",
            payload=encode_array_bundle(
                source_indices=np.asarray(source_indices, dtype=np.int64)
            ),
            timeout=self.model.timeout,
        )


class RemoteWhisper:
    def __init__(self, endpoint: str, *, timeout: float = 300.0):
        self.endpoint = normalize_endpoint(endpoint)
        self.timeout = timeout
        self.is_remote = True

        model_info = _request_json(self.endpoint, MODEL_INFO_PATH)
        self.dims = ModelDimensions(**model_info["dims"])
        self.server_device = model_info["device"]
        self.server_model_mode = model_info.get("model_mode")
        self.input_dtype = model_info.get("input_dtype", "float32")
        self.supports_client_fp16 = self.input_dtype == "float16"
        self.supports_word_timestamps = False
        self.uses_decoder_self_attention_kv_cache = model_info.get(
            "decoder_self_attention_kv_cache",
            model_info.get("dual_decoder_self_attention_pipeline", False),
        )
        self.uses_split_decoder_self_attention_pipeline = model_info.get(
            "split_decoder_self_attention_pipeline",
            model_info.get("dual_decoder_self_attention_pipeline", False),
        )

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def is_multilingual(self) -> bool:
        return self.dims.n_vocab >= 51865

    @property
    def num_languages(self) -> int:
        return self.dims.n_vocab - 51765 - int(self.is_multilingual)

    def embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        response = _request_bytes(
            self.endpoint,
            EMBED_AUDIO_PATH,
            method="POST",
            payload=encode_array_bundle(mel=tensor_to_numpy(mel)),
            timeout=self.timeout,
        )
        payload = decode_array_bundle(response)
        return torch.from_numpy(np.array(payload["audio_features"], copy=True))

    def encoder(self, mel: torch.Tensor) -> torch.Tensor:
        return self.embed_audio(mel)

    def logits(self, tokens: torch.Tensor, audio_features: torch.Tensor) -> torch.Tensor:
        response = _request_bytes(
            self.endpoint,
            LOGITS_PATH,
            method="POST",
            payload=encode_array_bundle(
                tokens=tokens.detach().cpu().contiguous().numpy().astype(np.int64, copy=False),
                audio_features=tensor_to_numpy(audio_features),
            ),
            timeout=self.timeout,
        )
        payload = decode_array_bundle(response)
        return torch.from_numpy(np.array(payload["logits"], copy=True))

    def create_inference(self, initial_token_length: int) -> FullSequenceInference:
        if self.uses_decoder_self_attention_kv_cache:
            return RemoteKvCacheInference(self, initial_token_length)
        return FullSequenceInference(self, initial_token_length)

    detect_language = detect_language_function
    decode = decode_function


def load_remote_model(endpoint: str, *, timeout: float = 300.0) -> RemoteWhisper:
    return RemoteWhisper(endpoint, timeout=timeout)