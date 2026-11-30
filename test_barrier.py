import threading
import time
import numpy as np
from ps_client import PSClient

from datetime import datetime

def log(message):
    print(f"{datetime.now().strftime('%H:%M:%S.%f')} {message}")

worker0_ready = threading.Event()

def worker0():
    with PSClient(worker_id=0) as ps:
        pull = ps.pull(start=10, length=2)
        weights = ps.wait(pull)

        push = ps.push(np.ones(2), deps=[pull])
        ps.wait(push)

        log("Worker 0 finished iteration 0")

        worker0_ready.set()

        log("Worker 0 attempting iteration 1 Pull...")
        pull = ps.pull(start=10, length=2)
        weights = ps.wait(pull)

        log("Worker 0 iteration 1 Pull completed")

def worker1():
    with PSClient(worker_id=1) as ps:
        pull = ps.pull(start=10, length=2)
        weights = ps.wait(pull)

        worker0_ready.wait()
        time.sleep(3)

        log("Worker 1 now pushing iteration 0")

        push = ps.push(np.ones(2), deps=[pull])
        ps.wait(push)

        log("Worker 1 finished iteration 0")

t0 = threading.Thread(target=worker0)
t1 = threading.Thread(target=worker1)

t0.start()
t1.start()

t0.join()
t1.join()