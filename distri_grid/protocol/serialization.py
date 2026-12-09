"""
Serialization and deserialization utilities for PyTorch tensors and messages over WebSockets.
"""
import io
import base64
import json
import struct
from typing import Dict, Any, Union, Optional, Tuple
import numpy as np
import torch
from distri_grid.protocol.messages import (
    MessageType,
    BaseMessage,
    WorkerRegistration,
    WorkerRegistrationResponse,
    HeartbeatMessage,
    TaskAssignMessage,
    TaskStatusMessage,
    BatchRequestMessage,
    BatchDataMessage,
    StepFeedbackMessage,
    CheckpointUploadMessage,
    MiningFeedbackMessage,
    CommandMessage,
)

# Registry mapping MessageType to Pydantic models
MESSAGE_CLASS_MAP = {
    MessageType.REGISTER: WorkerRegistration,
    MessageType.REGISTER_ACK: WorkerRegistrationResponse,
    MessageType.HEARTBEAT: HeartbeatMessage,
    MessageType.TASK_ASSIGN: TaskAssignMessage,
    MessageType.TASK_STATUS: TaskStatusMessage,
    MessageType.BATCH_REQUEST: BatchRequestMessage,
    MessageType.BATCH_DATA: BatchDataMessage,
    MessageType.STEP_FEEDBACK: StepFeedbackMessage,
    MessageType.CHECKPOINT_UPLOAD: CheckpointUploadMessage,
    MessageType.MINING_FEEDBACK: MiningFeedbackMessage,
    MessageType.COMMAND: CommandMessage,
}


def serialize_tensors(tensors: Dict[str, torch.Tensor]) -> str:
    """
    Serializes a dictionary of PyTorch tensors into a base64-encoded string.
    Zero-disk in-memory buffer.
    """
    buffer = io.BytesIO()
    # Detach and move to cpu before serialization for safety
    cpu_tensors = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
    torch.save(cpu_tensors, buffer)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def deserialize_tensors(payload_b64: str, device: Union[str, torch.device] = "cpu") -> Dict[str, torch.Tensor]:
    """
    Deserializes a base64-encoded string back into a dictionary of PyTorch tensors,
    directly mapped to the target device (CPU/CUDA/MPS).
    """
    raw_bytes = base64.b64decode(payload_b64.encode("utf-8"))
    buffer = io.BytesIO(raw_bytes)
    tensors = torch.load(buffer, map_location=device, weights_only=False)
    return tensors


_DTYPE_TO_NP = {
    "torch.float32": np.float32,
    "torch.float16": np.float16,
    "torch.float64": np.float64,
    "torch.int64": np.int64,
    "torch.int32": np.int32,
    "torch.int16": np.int16,
    "torch.int8": np.int8,
    "torch.uint8": np.uint8,
    "torch.bool": np.bool_,
}


def pack_binary_batch(
    task_id: str,
    batch_id: int,
    epoch: int,
    step: int,
    is_last_batch: bool,
    tensors: Dict[str, torch.Tensor],
) -> bytes:
    """
    Packs a batch of tensors into a zero-base64 binary frame:
    [4-byte uint32 header_len][UTF-8 JSON header][raw contiguous tensor bytes...]
    """
    tensor_meta = []
    chunks = []
    for key, t in tensors.items():
        dtype_str = str(t.dtype)
        if dtype_str in _DTYPE_TO_NP:
            arr = np.ascontiguousarray(t.detach().cpu().numpy())
            raw = arr.tobytes()
            tensor_meta.append({
                "key": key,
                "dtype": dtype_str,
                "shape": list(t.shape),
                "nbytes": len(raw),
                "format": "raw",
            })
            chunks.append(raw)
        else:
            buf = io.BytesIO()
            torch.save(t.detach().cpu(), buf)
            raw = buf.getvalue()
            tensor_meta.append({
                "key": key,
                "dtype": dtype_str,
                "shape": list(t.shape),
                "nbytes": len(raw),
                "format": "torch",
            })
            chunks.append(raw)

    header = json.dumps({
        "type": MessageType.BATCH_DATA.value,
        "task_id": task_id,
        "batch_id": batch_id,
        "epoch": epoch,
        "step": step,
        "is_last_batch": is_last_batch,
        "tensors": tensor_meta,
    }).encode("utf-8")

    return struct.pack("!I", len(header)) + header + b"".join(chunks)


def unpack_binary_batch(
    frame: bytes,
    device: Union[str, torch.device] = "cpu",
    pin_memory: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """
    Unpacks a binary batch frame into (header_dict, tensors_dict).
    If pin_memory=True and device is CPU, allocates pinned host tensors for fast non-blocking H2D DMA.
    """
    (header_len,) = struct.unpack("!I", frame[:4])
    header = json.loads(frame[4 : 4 + header_len].decode("utf-8"))
    offset = 4 + header_len

    tensors: Dict[str, torch.Tensor] = {}
    target_device = torch.device(device)
    for meta in header["tensors"]:
        nbytes = meta["nbytes"]
        raw = frame[offset : offset + nbytes]
        offset += nbytes

        if meta.get("format") == "raw":
            np_dtype = _DTYPE_TO_NP[meta["dtype"]]
            arr = np.frombuffer(raw, dtype=np_dtype).copy().reshape(meta["shape"])
            t = torch.from_numpy(arr)
            if pin_memory and target_device.type == "cpu":
                t = t.pin_memory()
            elif target_device.type != "cpu":
                t = t.to(target_device)
        else:
            t = torch.load(io.BytesIO(raw), map_location=target_device, weights_only=False)
            if pin_memory and target_device.type == "cpu":
                t = t.pin_memory()

        tensors[meta["key"]] = t

    return header, tensors


def serialize_model_state(state_dict: Dict[str, Any]) -> str:
    """
    Serializes a model or optimizer state_dict to base64 string.
    """
    buffer = io.BytesIO()
    cpu_state = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            cpu_state[k] = v.detach().cpu()
        elif isinstance(v, dict):
            cpu_state[k] = {
                sub_k: sub_v.detach().cpu() if isinstance(sub_v, torch.Tensor) else sub_v
                for sub_k, sub_v in v.items()
            }
        else:
            cpu_state[k] = v
    torch.save(cpu_state, buffer)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def deserialize_model_state(payload_b64: str, device: Union[str, torch.device] = "cpu") -> Dict[str, Any]:
    """
    Deserializes model/optimizer state_dict from base64 string.
    """
    raw_bytes = base64.b64decode(payload_b64.encode("utf-8"))
    buffer = io.BytesIO(raw_bytes)
    return torch.load(buffer, map_location=device, weights_only=False)


def pack_message(msg: BaseMessage) -> str:
    """
    Serializes a Pydantic message model to a JSON string.
    """
    return msg.model_dump_json()


def unpack_message(data: Union[str, bytes]) -> BaseMessage:
    """
    Parses a JSON string/bytes into the corresponding typed Pydantic message.
    """
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    
    parsed = json.loads(data)
    msg_type = MessageType(parsed.get("type"))
    model_cls = MESSAGE_CLASS_MAP.get(msg_type, BaseMessage)
    return model_cls(**parsed)
