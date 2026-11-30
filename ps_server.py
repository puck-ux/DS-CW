"""gRPC interface for the parameter server. Run: python ps_server.py"""

from concurrent import futures
from multiprocessing import context

import grpc
import ps_pb2
import ps_pb2_grpc
import argparse

from config import DEFAULT_PORT, SERVER_THREADS, NUM_KEYS
from server import ParameterServer, PartitionMismatchError

class ParameterServerServicer(ps_pb2_grpc.ParameterServerServicer):
    def __init__(self, start_key, end_key):
        self.parameter_server = ParameterServer(start_key, end_key)

    def Push(self, request, context):
        try:
            handle_id = self.parameter_server.submit_push(
                request.grads,
                request.deps, 
                iteration=request.iteration,
                worker_id=request.worker_id
            )
            return ps_pb2.TaskHandle(handle_id=handle_id)
        
        except PartitionMismatchError as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    def Pull(self, request, context):
        try:
            if request.sparse_keys:
                handle_id = self.parameter_server.submit_pull(
                    keys=request.sparse_keys,
                    deps=request.deps, 
                    iteration=request.iteration)
            elif request.HasField("range"):
                handle_id = self.parameter_server.submit_pull(
                    start=request.range.start_idx,
                    length=request.range.length,
                    deps=request.deps,
                    iteration=request.iteration
                )
            else:
                handle_id = self.parameter_server.submit_pull(
                    deps=request.deps, 
                    iteration=request.iteration
                )
            return ps_pb2.TaskHandle(handle_id=handle_id)
        
        except PartitionMismatchError as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    def Wait(self, request, context):
        try:
            weights = self.parameter_server.wait_task(request.handle_id)
            return ps_pb2.WaitResponse(weights=weights if weights is not None else [])
        except KeyError as exc: context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except RuntimeError as exc: context.abort(grpc.StatusCode.INTERNAL, str(exc))

def serve(port=DEFAULT_PORT, start_key=0, end_key=NUM_KEYS):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=SERVER_THREADS))
    servicer = ParameterServerServicer(start_key, end_key)
    ps_pb2_grpc.add_ParameterServerServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{port}")
    print(f"Server starts on port {port}, "f"owning keys [{start_key}, {end_key})")
    server.start()
    server.wait_for_termination()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int, nargs="?", default=DEFAULT_PORT)
    parser.add_argument("start_key", type=int, nargs="?", default=0)
    parser.add_argument("end_key", type=int, nargs="?", default=NUM_KEYS)

    args = parser.parse_args()
    serve(args.port, args.start_key, args.end_key)