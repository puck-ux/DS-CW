from concurrent import futures
import grpc

import ps_pb2
import ps_pb2_grpc

from config import SERVER_MANAGER_ADDRESS
from partition import get_partitions

class ServerManagerServicer(ps_pb2_grpc.ServerManagerServicer):

    def GetPartitions(self, request, context):
        response = ps_pb2.PartitionResponse()
        for address, start, end in get_partitions():
            response.partitions.add(address=address,start_idx=start,end_idx=end)
        return response

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    ps_pb2_grpc.add_ServerManagerServicer_to_server(ServerManagerServicer(), server)
    port = SERVER_MANAGER_ADDRESS.rsplit(":", 1)[1]
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"Server Manager running on {SERVER_MANAGER_ADDRESS}")
    server.wait_for_termination()

if __name__ == "__main__":
    serve()