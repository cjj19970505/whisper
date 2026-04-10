import io
import json
import struct
from typing import Any, Iterable, List, Sequence

import numpy as np
import torch


API_PREFIX = "/v1"
HEALTH_PATH = f"{API_PREFIX}/health"
MODEL_INFO_PATH = f"{API_PREFIX}/model-info"
DETECT_LANGUAGE_PATH = f"{API_PREFIX}/detect-language"
DECODE_PATH = f"{API_PREFIX}/decode"
EMBED_AUDIO_PATH = f"{API_PREFIX}/embed-audio"
LOGITS_PATH = f"{API_PREFIX}/logits"
REARRANGE_KV_CACHE_PATH = f"{API_PREFIX}/rearrange-kv-cache"


def normalize_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip()
    if "://" not in endpoint:
        endpoint = f"http://{endpoint}"
    return endpoint.rstrip("/")


def encode_json_payload(value: Any) -> np.ndarray:
    return np.frombuffer(json.dumps(value).encode("utf-8"), dtype=np.uint8)


def decode_json_payload(value: np.ndarray) -> Any:
    raw = np.asarray(value, dtype=np.uint8).tobytes()
    if not raw:
        return None
    return json.loads(raw.decode("utf-8"))


def encode_npz_payload(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def decode_npz_payload(payload: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def encode_array_bundle(**arrays: np.ndarray) -> bytes:
    metadata: dict[str, dict[str, Any]] = {}
    raw_parts: List[bytes] = []
    offset = 0

    for name, value in arrays.items():
        array = np.ascontiguousarray(value)
        raw = array.tobytes(order="C")
        metadata[name] = {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "offset": offset,
            "nbytes": len(raw),
        }
        raw_parts.append(raw)
        offset += len(raw)

    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(metadata_bytes)) + metadata_bytes + b"".join(raw_parts)


def decode_array_bundle(payload: bytes) -> dict[str, np.ndarray]:
    if len(payload) < 8:
        raise ValueError("binary tensor payload is too small to contain a header")

    metadata_size = struct.unpack("<Q", payload[:8])[0]
    metadata_end = 8 + metadata_size
    if metadata_end > len(payload):
        raise ValueError("binary tensor payload metadata is truncated")

    metadata = json.loads(payload[8:metadata_end].decode("utf-8"))
    raw_payload = memoryview(payload)[metadata_end:]

    arrays: dict[str, np.ndarray] = {}
    for name, descriptor in metadata.items():
        offset = int(descriptor["offset"])
        nbytes = int(descriptor["nbytes"])
        array_bytes = raw_payload[offset : offset + nbytes]
        if len(array_bytes) != nbytes:
            raise ValueError(f"binary tensor payload for {name} is truncated")
        array = np.frombuffer(array_bytes, dtype=np.dtype(descriptor["dtype"]))
        arrays[name] = array.reshape(tuple(descriptor["shape"])).copy()

    return arrays


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().contiguous().numpy()


def numpy_to_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def pack_token_sequences(sequences: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int32)
    flat: List[int] = [token for sequence in sequences for token in sequence]
    return lengths, np.asarray(flat, dtype=np.int32)


def unpack_token_sequences(lengths: Iterable[int], flat: np.ndarray) -> List[List[int]]:
    sequences: List[List[int]] = []
    offset = 0
    flat_tokens = np.asarray(flat, dtype=np.int32)
    for length in lengths:
        next_offset = offset + int(length)
        sequences.append(flat_tokens[offset:next_offset].astype(np.int32).tolist())
        offset = next_offset
    return sequences