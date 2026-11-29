from config import NUM_KEYS, SERVER_ADDRESSES

def get_partitions():
    num_servers = len(SERVER_ADDRESSES)

    if num_servers == 0 or num_servers > NUM_KEYS:
        raise ValueError("Invalid number of servers")

    base_size, remainder = divmod(NUM_KEYS, num_servers)

    partitions = []
    start = 0

    for i, address in enumerate(SERVER_ADDRESSES):
        size = base_size + (1 if i < remainder else 0)
        end = start + size

        partitions.append((address, start, end))
        start = end

    return partitions