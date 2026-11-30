import threading
import numpy as np
from ps_client import PSClient

def run_worker(worker_id, start, length):
    keys = np.arange(start, start + length)

    with PSClient(worker_id=worker_id) as ps:
        for _ in range(1):
            pull = ps.pull(start=start, length=length)
            weights = ps.wait(pull)

            grads = np.ones(length)
            push = ps.push(grads, deps=[pull])
            ps.wait(push)

    print(f"Worker {worker_id} finished")

# Worker 0 updates [10, 30)
# Worker 1 updates [20, 40)
t0 = threading.Thread(target=run_worker, args=(0, 10, 20))
t1 = threading.Thread(target=run_worker, args=(1, 20, 20))

t0.start()
t1.start()

t0.join()
t1.join()