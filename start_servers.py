import subprocess
import sys

from partition import get_partitions

processes = []

try:
    for address, start, end in get_partitions():
        port = address.rsplit(":", 1)[1]
        print(f"Starting server on port {port}: keys [{start}, {end})")
        process = subprocess.Popen([sys.executable,"ps_server.py",port,str(start),str(end)])
        processes.append(process)
    print("All servers started. Press Ctrl+C to stop.")
    for process in processes: process.wait()

except KeyboardInterrupt:
    print("\nStopping servers...")
    for process in processes: process.terminate()
    for process in processes: process.wait()