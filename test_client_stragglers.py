import threading
import time
import numpy as np

from simulated_client import SimulatedClient
from config import NUM_KEYS, SEED
from ps_client import PSClient

w_star = np.random.default_rng(SEED).normal(size=NUM_KEYS)

def client_worker(client_id, compute_time):
    client = SimulatedClient(client_id,"localhost:8000",w_star,compute_time)
    try:
        for iteration in range(5):
            #print(f"Worker {client_id}: starting iteration {iteration + 1}", flush=True)
            client.run_iteration(start=0, length=5)
            #print(f"Worker {client_id}: completed iteration {iteration + 1}", flush=True)
    finally:
        client.close()

compute_times = [0.01, 0.01, 0.01, 0.01, 0.01]
compute_times[2] += 0.2  # Worker 2 is the straggler

# Get initial server weights before workers start.
with PSClient("localhost:8000") as ps:
    pull = ps.pull(start=0, length=5)
    initial_weights = ps.wait(pull)

print("Target weights (w_star):", w_star[:5])
print("Initial server weights:", initial_weights)

threads = []
start = time.perf_counter()

for i, compute_time in enumerate(compute_times):
    thread = threading.Thread(target=client_worker, args=(i, compute_time))
    threads.append(thread)
    thread.start()

for thread in threads:
    thread.join()

# Get final server weights after all workers finish.
with PSClient("localhost:8000") as ps:
    pull = ps.pull(start=0, length=5)
    final_weights = ps.wait(pull)

print("\nTarget weights:       ", w_star[:5])
print("Initial weights:     ", initial_weights)
print("Final weights:       ", final_weights)

print("\nInitial RMSE:", np.sqrt(np.mean((initial_weights - w_star[:5])**2)))
print("Final RMSE:  ", np.sqrt(np.mean((final_weights - w_star[:5])**2)))

print(f"\nElapsed time: {time.perf_counter() - start:.3f}s")