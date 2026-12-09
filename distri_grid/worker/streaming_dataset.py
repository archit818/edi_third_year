"""
Worker-side Zero-Disk Streaming Dataset and Staging Buffer Queue.
Fetches mini-batches over WebSocket directly into RAM (with optional pinned memory),
supports pre-warmup buffering and dynamic batch coalescing, and guarantees no
dataset files are ever written to the worker PC's disk.
"""
import time
import asyncio
from typing import Dict, Any, Optional, List
import psutil
import torch
from distri_grid.protocol.serialization import deserialize_tensors, unpack_binary_batch


class StreamingBatchQueue:
    """
    Asynchronous in-memory staging buffer for PyTorch workers.
    Maintains a pre-warmed buffer in host RAM (pinned when CUDA is active) to
    eliminate network stalls during training.
    """

    def __init__(self, max_prefetch: int = 256, device: str = "cpu", max_ram_fraction: float = 0.25):
        self.device = device
        self.pin_memory = "cuda" in str(device)
        self.max_prefetch = max_prefetch
        total_ram = psutil.virtual_memory().total
        self.max_ram_bytes = max(256 * 1024 * 1024, int(total_ram * max_ram_fraction))
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=max_prefetch)
        self.is_finished = False
        self.starvation_count = 0
        self.total_received = 0
        self.buffered_bytes = 0

    async def put_batch(self, payload_b64: str, epoch: int, step: int, is_last: bool):
        """
        Deserializes received JSON/base64 batch in memory and queues it.
        """
        target_dev = "cpu" if self.pin_memory else self.device
        tensors = await asyncio.to_thread(deserialize_tensors, payload_b64, target_dev)
        if self.pin_memory:
            tensors = {
                k: v.pin_memory() if isinstance(v, torch.Tensor) and v.device.type == "cpu" else v
                for k, v in tensors.items()
            }
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values() if isinstance(t, torch.Tensor))
        await self.queue.put({
            "tensors": tensors,
            "epoch": epoch,
            "step": step,
            "is_last": is_last,
            "nbytes": nbytes,
        })
        self.total_received += 1
        self.buffered_bytes += nbytes
        if is_last:
            self.is_finished = True

    async def put_binary_batch(self, frame: bytes):
        """
        Unpacks a binary batch frame into host RAM (pinned when CUDA is active) and queues it.
        """
        target_dev = "cpu" if self.pin_memory else self.device
        header, tensors = await asyncio.to_thread(unpack_binary_batch, frame, target_dev, self.pin_memory)
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values() if isinstance(t, torch.Tensor))
        is_last = bool(header.get("is_last_batch", False))
        await self.queue.put({
            "tensors": tensors,
            "epoch": header["epoch"],
            "step": header["step"],
            "is_last": is_last,
            "nbytes": nbytes,
        })
        self.total_received += 1
        self.buffered_bytes += nbytes
        if is_last:
            self.is_finished = True

    async def wait_for_warmup(self, min_batches: int = 16, timeout: float = 3.0):
        """
        Waits briefly at job start so an initial batch buffer is staged before training begins.
        """
        deadline = time.monotonic() + timeout
        while self.queue.qsize() < min_batches and not self.is_finished:
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.02)

    async def get_next_batch(self, timeout: float = 30.0) -> Optional[Dict[str, Any]]:
        """
        Retrieves next batch for training. Returns None when dataset stream is exhausted.
        """
        if self.is_finished and self.queue.empty():
            return None

        was_empty = self.queue.empty()
        t0 = time.monotonic()
        try:
            item = await asyncio.wait_for(self.queue.get(), timeout=timeout)
            self.buffered_bytes = max(0, self.buffered_bytes - item.get("nbytes", 0))
            if was_empty and not self.is_finished and (time.monotonic() - t0) > 0.01:
                self.starvation_count += 1
            return item
        except asyncio.TimeoutError:
            if not self.is_finished:
                self.starvation_count += 1
            return None

    async def get_coalesced_batch(
        self,
        coalesce_k: int = 1,
        timeout: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieves up to coalesce_k buffered batches and concatenates them into a single
        larger batch so GPU SM utilization scales without waiting on the network.
        """
        first = await self.get_next_batch(timeout=timeout)
        if first is None:
            return None

        if coalesce_k <= 1 or first["is_last"] or self.queue.empty():
            first["coalesced_count"] = 1
            return first

        items: List[Dict[str, Any]] = [first]
        while len(items) < coalesce_k and not self.queue.empty():
            try:
                nxt = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self.buffered_bytes = max(0, self.buffered_bytes - nxt.get("nbytes", 0))
            items.append(nxt)
            if nxt["is_last"]:
                break

        if len(items) == 1:
            first["coalesced_count"] = 1
            return first

        keys = list(first["tensors"].keys())
        merged_tensors: Dict[str, torch.Tensor] = {}
        for k in keys:
            parts = [it["tensors"][k] for it in items if k in it["tensors"]]
            if len(parts) == len(items):
                merged_tensors[k] = torch.cat(parts, dim=0)
            else:
                merged_tensors[k] = first["tensors"][k]

        last_item = items[-1]
        return {
            "tensors": merged_tensors,
            "epoch": last_item["epoch"],
            "step": last_item["step"],
            "is_last": any(it["is_last"] for it in items),
            "coalesced_count": len(items),
        }

    def has_ram_budget(self) -> bool:
        return self.buffered_bytes < self.max_ram_bytes

    def pop_starvation_count(self) -> int:
        count = self.starvation_count
        self.starvation_count = 0
        return count

    def mark_finished(self):
        self.is_finished = True

    def clear(self):
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except Exception:
                break
        self.buffered_bytes = 0
        self.starvation_count = 0
        self.total_received = 0
        self.is_finished = False
