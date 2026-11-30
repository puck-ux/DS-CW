# Model & Correctness Oracle
NUM_KEYS = 100
# Gradients are summed across m workers, so the correctness oracle converges
# iff 0 < LR * m < 2 (e.g. LR = 0.05 supports up to m = 39 concurrent workers).
LR = 0.05
STEPS = 50
SEED = 0  # seed for the hidden target vector

NUM_WORKERS = 2

# TAU controls how far ahead a worker can progress relative to the slowest worker.
# TAU = 0: wait for all workers to complete the previous iteration.
# TAU > 0: allow bounded staleness.
# TAU = infinity: do not wait for other workers.
TAU = float("inf")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_ADDRESS = "localhost:8000"
SERVER_THREADS = 64

# Server addresses, in partition order.
SERVER_ADDRESSES = [
    "localhost:50051",
    "localhost:50052",
    "localhost:50053"
]

SERVER_MANAGER_ADDRESS = "localhost:50050"