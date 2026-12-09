"""
Dynamic PyTorch ML Execution Engine for DistriGrid Worker Nodes.
Executes training loops on GPU using streamed batches from RAM, computes metrics,
and streams checkpoints back to the Master node.
"""
import time
import asyncio
import logging
from typing import Dict, Any, Optional, Callable, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from distri_grid.protocol.messages import (
    TaskAssignMessage,
    StepFeedbackMessage,
    CheckpointUploadMessage,
    TaskState,
)
from distri_grid.protocol.serialization import serialize_model_state, deserialize_model_state
from distri_grid.worker.streaming_dataset import StreamingBatchQueue

logger = logging.getLogger("distri_grid.ml_runner")


class MLRunner:
    """
    Executes a PyTorch training task in memory on the worker device (CUDA/CPU),
    with staging warmup and exponential buffer / super-batch auto-tuning.
    """

    def __init__(self, device: str = "cpu", profiler: Optional[Any] = None):
        self.device = torch.device(device)
        self.profiler = profiler
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.criterion: Optional[nn.Module] = None
        self.task_assign: Optional[TaskAssignMessage] = None
        self.batch_queue: Optional[StreamingBatchQueue] = None

        self.is_running = False
        self.is_paused = False
        self.checkpoint_interval_steps = 25  # Sync checkpoint every 25 micro-batches

    def initialize_task(self, assign_msg: TaskAssignMessage, batch_queue: StreamingBatchQueue):
        """
        Dynamically builds the model, optimizer, and loss criterion.
        """
        self.task_assign = assign_msg
        self.batch_queue = batch_queue
        hyperparams = assign_msg.hyperparams or {}

        # 1. Instantiate Model
        if assign_msg.model_code and assign_msg.model_class_name:
            local_scope: Dict[str, Any] = {"torch": torch, "nn": nn, "F": F}
            exec(assign_msg.model_code, globals(), local_scope)
            model_cls = local_scope.get(assign_msg.model_class_name)
            if not model_cls:
                raise ValueError(f"Class '{assign_msg.model_class_name}' not found in provided model_code.")
            model_kwargs = hyperparams.get("model_kwargs") or {}
            self.model = model_cls(**model_kwargs)
        else:
            # Fallback simple linear/mlp model if none specified
            in_dim = hyperparams.get("input_dim", 784)
            num_classes = hyperparams.get("num_classes", 10)
            self.model = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_dim, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )

        try:
            self.model.to(self.device)
        except Exception as e:
            logger.warning(f"Could not place model on {self.device} ({e}). Falling back to CPU.")
            self.device = torch.device("cpu")
            self.model.to(self.device)

        # 2. Setup Optimizer
        lr = hyperparams.get("lr", 0.001)
        opt_name = hyperparams.get("optimizer", "Adam").lower()
        if opt_name == "sgd":
            self.optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        elif opt_name == "adamw":
            self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        # 3. Setup Loss Criterion
        loss_name = hyperparams.get("loss", "CrossEntropyLoss").lower()
        if "mse" in loss_name:
            self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.CrossEntropyLoss()

        # 4. Restore Checkpoint if resuming
        if assign_msg.initial_checkpoint_b64:
            state = deserialize_model_state(assign_msg.initial_checkpoint_b64, device=self.device)
            if "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
            if "optimizer_state_dict" in state and self.optimizer:
                try:
                    self.optimizer.load_state_dict(state["optimizer_state_dict"])
                except Exception:
                    pass
            logger.info("Restored model weights from initial master checkpoint.")

        self.checkpoint_interval_steps = hyperparams.get("checkpoint_interval_steps", 25)

    async def run_training_loop(
        self,
        worker_id: str,
        on_step_feedback: Callable[[StepFeedbackMessage], Any],
        on_checkpoint: Callable[[CheckpointUploadMessage], Any],
        request_more_batches_cb: Callable[[], Any],
    ):
        """
        Consumes batches from the in-memory queue, trains the model, and yields feedback.
        """
        if not self.model or not self.optimizer or not self.criterion or not self.batch_queue:
            raise RuntimeError("MLRunner has not been initialized.")

        self.is_running = True
        self.is_paused = False
        self.model.train()

        logger.info(f"Starting PyTorch training loop on device: {self.device}")

        buffer_target = 32
        coalesce_k = 1
        max_coalesce_k = 64
        max_buffer_target = max(32, getattr(self.batch_queue, "max_prefetch", 256))
        last_gpu_util: Optional[float] = None
        last_tune_time = time.monotonic()

        def _request_batches(count: int, force: bool = False):
            try:
                request_more_batches_cb(count, force=force)
            except TypeError:
                try:
                    request_more_batches_cb(count)
                except TypeError:
                    request_more_batches_cb()

        # Pre-warm staging buffer on the slave before launching compute
        _request_batches(buffer_target)
        await self.batch_queue.wait_for_warmup(min_batches=min(24, buffer_target), timeout=2.5)
        logger.info(
            f"Staging buffer warmed with {self.batch_queue.queue.qsize()} batches "
            f"(target={buffer_target}, coalesce_k={coalesce_k})"
        )

        def _train_step(inputs: torch.Tensor, targets: torch.Tensor):
            t0 = time.time()
            inp_dev = inputs.to(self.device, non_blocking=True)
            tgt_dev = targets.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(inp_dev)
            loss = self.criterion(outputs, tgt_dev)
            loss.backward()
            self.optimizer.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            step_time = max(0.0001, time.time() - t0)
            loss_val = float(loss.item())

            acc_val = None
            if len(outputs.shape) > 1 and outputs.shape[1] > 1:
                preds = torch.argmax(outputs, dim=1)
                correct = (preds == tgt_dev).sum().item()
                total = tgt_dev.size(0)
                acc_val = round((correct / total) * 100, 2)
                throughput = total / step_time
            else:
                throughput = inp_dev.size(0) / step_time

            return loss_val, acc_val, throughput, step_time, int(inp_dev.size(0))

        async def _maybe_autotune():
            nonlocal buffer_target, coalesce_k, last_tune_time, last_gpu_util
            now = time.monotonic()
            if now - last_tune_time < 1.0:
                return
            last_tune_time = now

            starvations = self.batch_queue.pop_starvation_count()
            if starvations > 0 and buffer_target < max_buffer_target:
                buffer_target = min(max_buffer_target, buffer_target * 2)
                logger.info(f"[AutoTuner] Queue starved ({starvations}x) -> ramping buffer_target to {buffer_target}")

            if self.device.type == "cuda" and self.profiler is not None:
                smi = await asyncio.to_thread(self.profiler._query_nvidia_smi)
                if smi:
                    last_gpu_util = smi.get("gpu_util_percent")
                    vram_used = smi.get("vram_used_mb", 0.0)
                    vram_total = smi.get("vram_total_mb", 1.0) or 1.0
                    vram_ratio = vram_used / vram_total

                    if last_gpu_util is not None and last_gpu_util < 80.0 and vram_ratio < 0.75:
                        # Keep plenty of buffer ahead when increasing coalesce_k
                        if buffer_target < max_buffer_target and self.batch_queue.queue.qsize() < coalesce_k * 4:
                            buffer_target = min(max_buffer_target, buffer_target * 2)
                        if coalesce_k < max_coalesce_k and self.batch_queue.queue.qsize() >= max(2, coalesce_k):
                            coalesce_k = min(max_coalesce_k, coalesce_k * 2)
                            logger.info(
                                f"[AutoTuner] GPU={last_gpu_util:.1f}% (<80%), VRAM={vram_ratio*100:.0f}% "
                                f"-> ramping coalesce_k={coalesce_k}, buffer_target={buffer_target}"
                            )

        step_counter = 0
        last_ckpt_bucket = 0
        try:
            while self.is_running:
                if self.is_paused:
                    await asyncio.sleep(0.5)
                    continue

                await _maybe_autotune()

                # Keep staging buffer topped up asynchronously
                if self.batch_queue.queue.qsize() <= max(4, buffer_target // 2) and not self.batch_queue.is_finished:
                    _request_batches(buffer_target)

                # Pull 1..coalesce_k buffered batches without blocking for missing extras
                batch_data = await self.batch_queue.get_coalesced_batch(coalesce_k=coalesce_k, timeout=5.0)
                if batch_data is None:
                    if self.batch_queue.is_finished:
                        logger.info("Dataset stream completed. Ending training loop.")
                        break
                    # Force refill if queue timed out waiting for network
                    _request_batches(buffer_target, force=True)
                    continue

                tensors = batch_data["tensors"]
                epoch = batch_data["epoch"]
                step = batch_data["step"]
                is_last = batch_data["is_last"]
                coalesced_count = batch_data.get("coalesced_count", 1)

                inputs = tensors.get("inputs")
                targets = tensors.get("targets")

                if inputs is None or targets is None:
                    continue

                # Run GPU forward/backward pass off the event loop so WebSocket prefetching runs concurrently
                try:
                    loss_val, acc_val, throughput, step_time, eff_bs = await asyncio.to_thread(
                        _train_step, inputs, targets
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    max_coalesce_k = max(1, coalesce_k // 2)
                    coalesce_k = max(1, coalesce_k // 2)
                    logger.warning(f"[AutoTuner] CUDA OOM! Backing off coalesce_k={coalesce_k}")
                    half = max(1, inputs.size(0) // 2)
                    loss_val, acc_val, throughput, step_time, eff_bs = await asyncio.to_thread(
                        _train_step, inputs[:half], targets[:half]
                    )
                except Exception as e:
                    if self.device.type != "cpu":
                        logger.warning(f"CUDA step failed ({e}). Falling back to CPU.")
                        self.device = torch.device("cpu")
                        self.model.to(self.device)
                        loss_val, acc_val, throughput, step_time, eff_bs = await asyncio.to_thread(
                            _train_step, inputs, targets
                        )
                    else:
                        raise

                step_counter += coalesced_count

                feedback = StepFeedbackMessage(
                    task_id=self.task_assign.task_id,
                    worker_id=worker_id,
                    epoch=epoch,
                    step=step,
                    loss=round(loss_val, 4),
                    accuracy=acc_val,
                    throughput_samples_sec=round(throughput, 1),
                    step_time_sec=round(step_time, 4),
                    gpu_util_percent=last_gpu_util,
                    effective_batch_size=eff_bs,
                    buffer_depth=self.batch_queue.queue.qsize(),
                )
                on_step_feedback(feedback)

                del inputs, targets

                ckpt_bucket = step_counter // max(1, self.checkpoint_interval_steps)
                if ckpt_bucket > last_ckpt_bucket or is_last:
                    last_ckpt_bucket = ckpt_bucket
                    # Include optimizer state on final checkpoint; keep intermediate syncs compact
                    state_bundle = {"model_state_dict": self.model.state_dict()}
                    if is_last:
                        state_bundle["optimizer_state_dict"] = self.optimizer.state_dict()
                    ckpt_payload = await asyncio.to_thread(serialize_model_state, state_bundle)
                    ckpt_msg = CheckpointUploadMessage(
                        task_id=self.task_assign.task_id,
                        worker_id=worker_id,
                        epoch=epoch,
                        step=step,
                        loss=loss_val,
                        accuracy=acc_val,
                        state_dict_b64=ckpt_payload,
                    )
                    on_checkpoint(ckpt_msg)

                if is_last:
                    break
        finally:
            self.is_running = False
            if self.batch_queue:
                self.batch_queue.clear()
            self.model = None
            self.optimizer = None
            self.criterion = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def pause(self):
        self.is_paused = True

    def resume(self):
        self.is_paused = False

    def stop(self):
        self.is_running = False
        if self.batch_queue:
            self.batch_queue.mark_finished()
