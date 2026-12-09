"""
DistriGrid SDK for easy programmatic PyTorch training across remote GPU clusters.
"""
import inspect
import asyncio
import httpx
from typing import Optional, Dict, Any, Type
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from distri_grid.protocol.serialization import serialize_tensors


class DistriTrainer:
    """
    High-level Python SDK interface to train PyTorch models on a running DistriGrid Master cluster.
    """

    def __init__(self, master_url: str = "http://localhost:8000"):
        self.master_url = master_url.rstrip("/")

    @staticmethod
    def extract_model_source(model_class: Type[nn.Module]) -> str:
        """Extracts source code definition of a PyTorch nn.Module class."""
        return inspect.getsource(model_class)

    @staticmethod
    def _extract_tensors_and_batch_size(dataloader: DataLoader):
        batch_size = getattr(dataloader, "batch_size", None) or 32
        ds = getattr(dataloader, "dataset", None)
        if isinstance(ds, TensorDataset) and len(ds.tensors) >= 2:
            return ds.tensors[0], ds.tensors[1], batch_size

        xs, ys = [], []
        for batch in dataloader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                xs.append(batch[0])
                ys.append(batch[1])
            else:
                raise ValueError("DataLoader batches must be (inputs, targets) pairs.")
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), batch_size

    async def fit_async(
        self,
        model_class: Type[nn.Module],
        dataloader: DataLoader,
        epochs: int = 5,
        lr: float = 0.001,
        optimizer: str = "Adam",
        loss_fn: str = "CrossEntropyLoss",
        job_id: Optional[str] = None,
        checkpoint_interval_steps: int = 25,
        model_kwargs: Optional[Dict[str, Any]] = None,
        target_worker: Optional[str] = None,
        wait: bool = True,
        on_progress: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Submits a custom model and dataset tensors to the running Master Hub, which
        streams mini-batches in memory to connected remote GPU worker(s).
        """
        model_code = self.extract_model_source(model_class)
        model_name = model_class.__name__
        inputs, targets, batch_size = self._extract_tensors_and_batch_size(dataloader)
        tensors_b64 = await asyncio.to_thread(
            serialize_tensors, {"inputs": inputs, "targets": targets}
        )

        payload = {
            "model_code": model_code,
            "model_class_name": model_name,
            "tensors_b64": tensors_b64,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "optimizer": optimizer,
            "loss": loss_fn,
            "checkpoint_interval_steps": checkpoint_interval_steps,
            "model_kwargs": model_kwargs or {},
            "job_id": job_id,
            "target_worker": target_worker,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.master_url}/api/jobs/submit", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"Master rejected job ({resp.status_code}): {resp.text}")

            data = resp.json()
            task_id = data["task_id"]
            if not wait:
                return data

            while True:
                await asyncio.sleep(0.5)
                job_resp = await client.get(f"{self.master_url}/api/jobs/{task_id}")
                if job_resp.status_code == 404:
                    raise RuntimeError(f"Job {task_id} disappeared from Master.")
                if job_resp.status_code != 200:
                    continue

                resp_json = job_resp.json()
                job_data = resp_json.get("job", {})
                if on_progress:
                    on_progress(job_data, data.get("total_steps"))

                state = (resp_json.get("status") or job_data.get("state") or "").lower()
                if state in ("completed", "done", "failed", "cancelled"):
                    return job_data

    def fit(self, *args, **kwargs) -> Dict[str, Any]:
        """Synchronous convenience wrapper around fit_async."""
        return asyncio.run(self.fit_async(*args, **kwargs))
