import time
import numpy as np

from ps_client import PSClient

class SimulatedClient:
    def __init__(self, client_id, w_star, compute_time=0.01):
        self.client_id = client_id
        self.client = PSClient(worker_id=client_id)
        self.w_star = w_star
        self.compute_time = compute_time

    def run_iteration(self, keys=None, start=None, length=None):
        pull = self.client.pull(keys=keys, start=start, length=length)
        weights = self.client.wait(pull)
        time.sleep(self.compute_time) # Simulate local computation
        target = self.w_star[keys] if keys is not None else self.w_star[start:start + length]
        grads = weights - target
        push = self.client.push(grads, deps=[pull])
        self.client.wait(push)

    def close(self):
        self.client.close()