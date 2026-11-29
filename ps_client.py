import grpc
import numpy as np
import ps_pb2
import ps_pb2_grpc

from config import SERVER_MANAGER_ADDRESS

class PSClient:
    def __init__(self):
        # Fetch the partition map from the Server Manager (Part C2)
        manager_channel = grpc.insecure_channel(SERVER_MANAGER_ADDRESS)
        manager_stub = ps_pb2_grpc.ServerManagerStub(manager_channel)
        response = manager_stub.GetPartitions(ps_pb2.PartitionRequest())
        self.servers = {}
        for partition in response.partitions:
            address = partition.address
            channel = grpc.insecure_channel(address)
            self.servers[address] = {
                "channel": channel, "stub": ps_pb2_grpc.ParameterServerStub(channel),
                "start": partition.start_idx, "end": partition.end_idx}
        manager_channel.close()

    def pull(self, keys=None, start=None, length=None, deps=None):
        if keys is not None:
            keys = np.asarray(keys)
        elif start is not None and length is not None:
            keys = np.arange(start, start + length)
        else:
            raise ValueError("Provide either keys or start and length")

        parts = []

        for address, server in self.servers.items():
            mask = (keys >= server["start"]) & (keys < server["end"])
            positions = np.where(mask)[0]
            if len(positions) == 0: continue
            server_keys = keys[positions]
            dep_ids = []
            request = ps_pb2.PullRequest(sparse_keys=server_keys.tolist(), deps=dep_ids)
            handle = server["stub"].Pull(request)
            parts.append({"address": address,"handle": handle,"positions": positions})

        return {"type": "pull","keys": keys,"parts": parts}

    def push(self, grads, deps):
        if len(deps) != 1 or deps[0]["type"] != "pull": raise ValueError("Push requires exactly one Pull dependency")
        pull_handle = deps[0]
        grads = np.asarray(grads)
        if len(grads) != len(pull_handle["keys"]): raise ValueError("Gradient count must match the number of pulled keys")
        parts = []
        for part in pull_handle["parts"]:
            address = part["address"]
            server = self.servers[address]
            server_grads = grads[part["positions"]] # Select gradients belonging to this server.
            request = ps_pb2.PushRequest(grads=server_grads.tolist(),deps=[part["handle"].handle_id])
            handle = server["stub"].Push(request)
            parts.append({"address": address,"handle": handle})
        return {"type": "push", "parts": parts}

    def wait(self, handle):
        if handle["type"] == "pull":
            weights = np.zeros(len(handle["keys"]))
            for part in handle["parts"]:
                address = part["address"]
                response = self.servers[address]["stub"].Wait(part["handle"])
                weights[part["positions"]] = response.weights
            return weights
        
        elif handle["type"] == "push":
            for part in handle["parts"]:
                address = part["address"]
                self.servers[address]["stub"].Wait(part["handle"])

    def close(self):
        for server in self.servers.values():
            server["channel"].close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
