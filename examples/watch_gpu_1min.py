"""
60-second GPU utilization test & telemetry watcher for DistriGrid.

Modes:
  1. cluster (default): Runs on the Master laptop, keeps submitting/running jobs on the
     connected friend's worker for ~60 seconds, and logs live GPU %, VRAM, Temp, and step rate.
  2. local: Runs directly on the friend's PC (bypassing network) for 60 seconds to verify
     local RTX CUDA saturation baseline.
"""
import argparse
import time
import statistics
import httpx


def run_cluster_test(server: str, workload: str, batch_size: int, epochs: int, lr: float, duration: int):
    server = server.rstrip("/")
    print(f"=== DistriGrid {duration}s Cluster GPU Watch Test ===")
    print(f"Master: {server} | Workload: {workload} | Batch Size: {batch_size} | Epochs/job: {epochs}")

    with httpx.Client(timeout=10.0) as client:
        workers_resp = client.get(f"{server}/api/workers")
        workers_resp.raise_for_status()
        workers = [w for w in workers_resp.json().get("workers", []) if w.get("is_alive")]
        if not workers:
            print("ERROR: No online workers found. Start a worker first.")
            return

        for w in workers:
            print(
                f"Online Worker: {w['name']} ({w['worker_id']}) | Host: {w['hostname']} | "
                f"GPU: {w['gpu_name']} ({w['gpu_vram_mb']} MB)"
            )

        gpu_utils = []
        vram_samples = []
        cpu_samples = []
        models_seen = set()

        start_time = time.time()
        end_time = start_time + duration
        current_task_id = None
        job_count = 0

        def submit_next_job():
            nonlocal job_count
            job_count += 1
            resp = client.post(
                f"{server}/api/jobs/synthetic",
                json={
                    "name": workload,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            tid = data["task_id"]
            model_name = data.get("job", {}).get("model_class_name", "unknown")
            models_seen.add(model_name)
            print(f"\n[Run #{job_count}] Submitted {tid} | Model on Master: {model_name}")
            return tid

        current_task_id = submit_next_job()

        print("\nTime  | Worker State | Epoch/Step | GPU %  | VRAM (MB)      | Temp  | CPU % | Loss")
        print("-" * 86)

        while time.time() < end_time:
            elapsed = int(time.time() - start_time)
            try:
                status_data = client.get(f"{server}/api/status").json()
                workers_data = client.get(f"{server}/api/workers").json().get("workers", [])
                w = next((x for x in workers_data if x.get("is_alive")), None)

                job_info = next(
                    (j for j in status_data.get("active_jobs", []) if j.get("task_id") == current_task_id),
                    {},
                )
                job_state = job_info.get("state", "unknown")
                cur_ep = job_info.get("current_epoch", 0)
                cur_step = job_info.get("current_step", 0)
                loss = job_info.get("latest_loss")
                loss_str = f"{loss:.4f}" if loss is not None else "--"

                if w:
                    gpu_u = w.get("gpu_util_percent")
                    vram_u = w.get("gpu_vram_used_mb") or 0.0
                    vram_t = w.get("gpu_vram_mb") or 0.0
                    temp = w.get("gpu_temp_c")
                    cpu_u = w.get("cpu_percent") or 0.0
                    w_state = w.get("task_state", "idle")

                    if gpu_u is not None:
                        gpu_utils.append(gpu_u)
                    vram_samples.append(vram_u)
                    cpu_samples.append(cpu_u)

                    gpu_str = f"{gpu_u:5.1f}%" if gpu_u is not None else "   -- "
                    temp_str = f"{temp:4.0f}C" if temp is not None else "  -- "
                    print(
                        f"{elapsed:3d}s  | {w_state:<12s} | E{cur_ep:<2d} S{cur_step:<4d}  | "
                        f"{gpu_str} | {vram_u:6.1f}/{vram_t:6.1f} | {temp_str} | {cpu_u:4.1f}% | {loss_str}"
                    )

                    # Re-submit if job completed or worker went idle before 60s elapsed
                    if (job_state == "completed" or w_state == "idle") and (end_time - time.time() > 3):
                        current_task_id = submit_next_job()
            except Exception as exc:
                print(f"{elapsed:3d}s  | Polling error: {exc}")

            time.sleep(1.0)

        print("\n=== 60s Cluster Test Summary ===")
        print(f"Models executed : {', '.join(sorted(models_seen)) or 'None'}")
        print(f"Jobs submitted  : {job_count}")
        if gpu_utils:
            print(
                f"GPU Utilization : avg={statistics.mean(gpu_utils):.1f}% | "
                f"max={max(gpu_utils):.1f}% | min={min(gpu_utils):.1f}%"
            )
        if vram_samples:
            print(f"VRAM Used (MB)  : avg={statistics.mean(vram_samples):.1f} | max={max(vram_samples):.1f}")
        if cpu_samples:
            print(f"Worker CPU %    : avg={statistics.mean(cpu_samples):.1f}% | max={max(cpu_samples):.1f}%")


def run_local_gpu_baseline(batch_size: int, duration: int):
    import torch
    import torch.nn as nn
    import torch.optim as optim

    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False on this machine.")
        return

    device = torch.device("cuda:0")
    print(f"=== Local CUDA {duration}s Baseline on {torch.cuda.get_device_name(0)} ===")

    model = nn.Sequential(
        nn.Conv2d(3, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(256, 10),
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    inputs = torch.randn(batch_size, 3, 32, 32, device=device)
    targets = torch.randint(0, 10, (batch_size,), device=device)

    steps = 0
    t_start = time.time()
    last_print = t_start
    while time.time() - t_start < duration:
        optimizer.zero_grad(set_to_none=True)
        out = model(inputs)
        loss = criterion(out, targets)
        loss.backward()
        optimizer.step()
        steps += 1

        now = time.time()
        if now - last_print >= 2.0:
            torch.cuda.synchronize()
            elapsed = now - t_start
            vram_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
            print(f"[{elapsed:5.1f}s] Steps: {steps:5d} | {steps/elapsed:6.1f} steps/s | Loss: {loss.item():.4f} | VRAM: {vram_mb:.1f} MB")
            last_print = now

    torch.cuda.synchronize()
    total_time = time.time() - t_start
    print(f"\nCompleted {steps} steps in {total_time:.1f}s ({steps/total_time:.1f} steps/s).")


def main():
    parser = argparse.ArgumentParser(description="1-minute GPU watch test for DistriGrid")
    parser.add_argument("--mode", choices=["cluster", "local"], default="cluster", help="Test via Master->Worker cluster or local CUDA baseline")
    parser.add_argument("--server", default="http://localhost:8000", help="Master server URL (cluster mode)")
    parser.add_argument("--workload", default="cnn", help="Workload name: 'cnn' or 'synthetic' (cluster mode)")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per submitted job (cluster mode)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--duration", type=int, default=60, help="Test duration in seconds")
    args = parser.parse_args()

    if args.mode == "local":
        run_local_gpu_baseline(batch_size=args.batch_size, duration=args.duration)
    else:
        run_cluster_test(
            server=args.server,
            workload=args.workload,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            duration=args.duration,
        )


if __name__ == "__main__":
    main()
