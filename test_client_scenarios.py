import threading
import time
import numpy as np

from simulated_client import SimulatedClient
from ps_client import PSClient
from config import NUM_KEYS, SEED

w_star = np.random.default_rng(SEED).normal(size=NUM_KEYS)

# Shared scenario flags
lock = threading.Lock()
killed_workers = set()
extra_delay_s = 0.0
drop_next = set()  # worker IDs that should drop their next step


def worker_fn(worker_id: int, iterations: int):
    client = SimulatedClient(worker_id, "localhost:8000", w_star, compute_time=0.02)
    completed = 0
    try:
        for it in range(1, iterations + 1):
            with lock:
                if worker_id in killed_workers:
                    print(f"[Worker {worker_id}] KILLED before iteration {it}", flush=True)
                    return
                delay = extra_delay_s
                should_drop = worker_id in drop_next
                if should_drop:
                    drop_next.remove(worker_id)

            if should_drop:
                print(f"[Worker {worker_id}] DROPPED iteration {it}", flush=True)
                time.sleep(0.02)
                continue

            if delay > 0:
                time.sleep(delay)

            t0 = time.perf_counter()
            client.run_iteration(start=0, length=10)
            completed += 1
            ms = (time.perf_counter() - t0) * 1000
            print(f"[Worker {worker_id}] iter {it} finished in {ms:.1f} ms", flush=True)
    finally:
        client.close()
        print(f"[Worker {worker_id}] exited (completed {completed} iterations)", flush=True)


def main():
    global extra_delay_s
    threads = []

    # Start 3 initial workers (0, 1, 2)
    for wid in range(3):
        th = threading.Thread(target=worker_fn, args=(wid, 8))
        threads.append(th)
        th.start()

    # 1. DELAY: inject 60 ms network/processing delay at t = 0.06s, clear at t = 0.16s
    time.sleep(0.06)
    with lock:
        extra_delay_s = 0.06
    print("--- SCENARIO: injected 60 ms delay ---", flush=True)

    time.sleep(0.10)
    with lock:
        extra_delay_s = 0.0
    print("--- SCENARIO: cleared delay ---", flush=True)

    # 2. DROP: force Worker 1 to drop its next iteration
    with lock:
        drop_next.add(1)
    print("--- SCENARIO: scheduled drop for Worker 1 ---", flush=True)

    # 3. KILL: terminate Worker 2 mid-run
    time.sleep(0.05)
    with lock:
        killed_workers.add(2)
    print("--- SCENARIO: killed Worker 2 ---", flush=True)

    # 4. ADD: spawn a new Worker 3 mid-run
    time.sleep(0.05)
    print("--- SCENARIO: adding Worker 3 ---", flush=True)
    new_th = threading.Thread(target=worker_fn, args=(3, 5))
    threads.append(new_th)
    new_th.start()

    for th in threads:
        th.join()

    # Verify server weights still converged cleanly toward w_star[:10]
    with PSClient("localhost:8000") as ps:
        final_w = ps.wait(ps.pull(start=0, length=10))
    err = np.linalg.norm(final_w - w_star[:10])
    print(f"All threads joined cleanly. Final L2 error on keys [0..9]: {err:.4f}")


if __name__ == "__main__":
    main()
