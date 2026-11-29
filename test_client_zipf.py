import threading
import time
from collections import Counter
import numpy as np

from simulated_client import SimulatedClient
from ps_client import PSClient
from config import NUM_KEYS, SEED

w_star = np.random.default_rng(SEED).normal(size=NUM_KEYS)


def sample_zipf_keys(rng: np.random.Generator, num_keys: int, sample_size: int, alpha: float) -> np.ndarray:
    """Sample unique keys from a Zipf power-law distribution over [0, num_keys)."""
    ranks = np.arange(1, num_keys + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, alpha)
    probs /= probs.sum()
    return np.sort(rng.choice(num_keys, size=min(sample_size, num_keys), replace=False, p=probs))


def zipf_worker(client_id: int, iterations: int, sample_size: int, alpha: float, key_counts: Counter, lock: threading.Lock):
    rng = np.random.default_rng(SEED + client_id)
    client = SimulatedClient(client_id, "localhost:8000", w_star, compute_time=0.01)
    try:
        for _ in range(iterations):
            keys = sample_zipf_keys(rng, NUM_KEYS, sample_size, alpha)
            with lock:
                key_counts.update(keys.tolist())
            client.run_iteration(keys=keys)
    finally:
        client.close()


def main():
    num_workers = 4
    iterations = 25
    sample_size = 10
    alpha = 1.5  # Higher alpha = stronger hot-key skew

    key_counts = Counter()
    lock = threading.Lock()
    threads = []

    start = time.perf_counter()
    for i in range(num_workers):
        th = threading.Thread(target=zipf_worker, args=(i, iterations, sample_size, alpha, key_counts, lock))
        threads.append(th)
        th.start()

    for th in threads:
        th.join()

    elapsed = time.perf_counter() - start
    print(f"Elapsed time: {elapsed:.3f}s")
    print("Top 5 hottest keys (key, access_count):", key_counts.most_common(5))
    print("Coldest 5 sampled keys:", key_counts.most_common()[-5:])

    # Check convergence on the 5 hottest keys vs. the entire vector
    with PSClient("localhost:8000") as ps:
        final_w = ps.wait(ps.pull(start=0, length=NUM_KEYS))

    hot_keys = [k for k, _ in key_counts.most_common(5)]
    hot_err = np.linalg.norm(final_w[hot_keys] - w_star[hot_keys])
    full_err = np.linalg.norm(final_w - w_star)
    print(f"L2 error on top 5 hot keys: {hot_err:.4f}")
    print(f"L2 error across all {NUM_KEYS} keys: {full_err:.4f}")


if __name__ == "__main__":
    main()
