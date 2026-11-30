from server import ParameterServer

server = ParameterServer(0, 100)

# Create two adjacent ranges with identical clocks.
server._split_and_increment_range(20, 40, 0)
server._split_and_increment_range(40, 60, 0)

for r in server.range_clocks:
    print(r)

server.task_executor.shutdown()