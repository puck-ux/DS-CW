import numpy as np
from ps_client import PSClient

with PSClient() as client:
    # Iteration 0: only the first server receives actual keys.
    pull = client.pull(keys=[1, 2, 3])
    weights = client.wait(pull)

    push = client.push(np.ones(3), deps=[pull])
    client.wait(push)

    print("Iteration:", client.iteration)

    # Iteration 1: access keys owned by the third server.
    pull = client.pull(keys=[70, 71])
    weights = client.wait(pull)

    print("Second pull:", weights)
    print("Barrier test passed")