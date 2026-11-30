"""Core parameter server implementation."""
import threading
from concurrent import futures

import numpy as np

from config import NUM_KEYS, LR, SERVER_THREADS, NUM_WORKERS, TAU

class PartitionMismatchError(ValueError):
    """Raised when a request targets keys outside this server's partition."""
    pass

class ParameterServer:
    def __init__(self, start_key=0, end_key=NUM_KEYS):
        self.start_key = start_key
        self.end_key = end_key
        if start_key < 0 or end_key > NUM_KEYS or start_key >= end_key: raise ValueError("Invalid partition range")
        self.range_clocks = [
            {"start": start_key, "end": end_key, "clock": [0] * NUM_WORKERS}
        ]
        
        self.w = np.zeros(NUM_KEYS)    # the model: one weight per key
        self.lock = threading.Lock()   # one request changes the weights at a time
        
        # Part A1: Asynchronous Task Management
        self.task_handle_counter = 0
        self.tasks = {}  # # Maps handle IDs to task information (type, data, keys, done, error)
        self.task_executor = futures.ThreadPoolExecutor(max_workers=SERVER_THREADS) # Executes submitted tasks in background threads
        
        self.worker_completed_iterations = [-1] * NUM_WORKERS # Tracks the highest iteration number completed by each worker
        self.completed_iteration = -1 # Tracks the highest iteration number that has been fully processed (all tasks for that iteration completed)
        self.iteration_condition = threading.Condition(self.lock) # lets tasks wait until the server reaches a particular iteration.
        
    def _split_and_increment_range(self, start, end, worker_id):
        if not 0 <= worker_id < NUM_WORKERS: raise ValueError("Invalid worker ID")
        new_ranges = []
        with self.lock:
            for current in self.range_clocks:
                r_start = current["start"]
                r_end = current["end"]
                clock = current["clock"]
                # No overlap: preserve the existing range.
                if end <= r_start or start >= r_end:
                    new_ranges.append(current)
                    continue
                # Preserve the section before the Push range.
                if r_start < start:
                    new_ranges.append({"start": r_start,"end": start,"clock": clock.copy()})
                # Add the overlapping section with an incremented clock.
                overlap_start = max(r_start, start)
                overlap_end = min(r_end, end)
                updated_clock = clock.copy()
                updated_clock[worker_id] += 1
                new_ranges.append({"start": overlap_start,"end": overlap_end,"clock": updated_clock})
                # Preserve the section after the Push range.
                if end < r_end: new_ranges.append({"start": end,"end": r_end,"clock": clock.copy()})
            merged_ranges = []
            for current in new_ranges:
                if (merged_ranges
                    and merged_ranges[-1]["end"] == current["start"]
                    and merged_ranges[-1]["clock"] == current["clock"]):
                    merged_ranges[-1]["end"] = current["end"]
                else:
                    merged_ranges.append(current)

            self.range_clocks = merged_ranges
        
    def _create_task_handle(self, task_type, keys=None, iteration=0):
        with self.lock:
            self.task_handle_counter += 1
            next_task_handle_id = self.task_handle_counter
            self.tasks[next_task_handle_id] = {
                "type": task_type,
                "data": None,
                "keys": keys,
                "iteration": iteration,
                "done": threading.Event(),
                "error": None
            }
        return next_task_handle_id
    
    def _finish_task(self, handle_id, data=None, error=None):
        with self.lock:
            task = self.tasks[handle_id]
            task["data"] = data
            task["error"] = error
            task["done"].set()
            
    def _validate_dependencies(self, dependency_ids):
        if len(set(dependency_ids)) != len(dependency_ids): raise ValueError("Duplicate dependency handles are not allowed")
        with self.lock:
            dependency_tasks = [self.tasks.get(dep_id) for dep_id in dependency_ids]
        if any(task is None for task in dependency_tasks): raise ValueError("Invalid dependency handle")
        return dependency_tasks
    
    def _execute_pull(self, handle_id, dependency_ids):
        try:
            with self.lock: iteration = self.tasks[handle_id]["iteration"]
            with self.iteration_condition: # Wait until the global staleness limit is satisfied before allowing the Pull.
                self.iteration_condition.wait_for( 
                    lambda: TAU == float("inf") or self.completed_iteration >= iteration - 1 - TAU)
                
            for dep_id in dependency_ids: # Wait for every declared dependency to complete
                with self.lock: dependency_task = self.tasks[dep_id]
                dependency_task["done"].wait()
                with self.lock: dependency_error = dependency_task["error"]
                if dependency_error:
                    self._finish_task(handle_id, error=dependency_error)
                    return

            with self.lock: # Retrieve weights after dependencies have completed
                task = self.tasks[handle_id]
                local_keys = task["keys"] - self.start_key
                weights = self.w[local_keys].tolist()
            self._finish_task(handle_id, data=weights)

        except Exception as exc:
            self._finish_task(handle_id, error=exc)
            
            
    def _execute_push(self, handle_id, dependency_ids, pull_handle_id, grads):
        try:
            for dep_id in dependency_ids: # Wait for every declared dependency to complete
                with self.lock: dependency_task = self.tasks[dep_id]
                dependency_task["done"].wait()
                with self.lock: dependency_error = dependency_task["error"]
                if dependency_error:
                    self._finish_task(handle_id, error=dependency_error)
                    return
            with self.lock: # Retrieve keys from the Pull dependency
                pull_task = self.tasks[pull_handle_id]
                keys = pull_task["keys"].copy() - self.start_key
                worker_id = self.tasks[handle_id]["worker_id"]

                np.add.at(self.w, keys, -LR * grads)

            if len(keys) > 0:
                sorted_keys = np.sort(keys)
                splits = np.where(np.diff(sorted_keys) > 1)[0] + 1
                key_groups = np.split(sorted_keys, splits)

                for group in key_groups:
                    start = int(group[0]) + self.start_key
                    end = int(group[-1]) + self.start_key + 1
                    self._split_and_increment_range(start, end, worker_id)
                    
                with self.lock:
                    print(
                        f"Worker {worker_id}: "
                        f"{len(self.range_clocks)} clock ranges, "
                        f"{len(self.range_clocks) * NUM_WORKERS} counters"
                    )
            
            with self.iteration_condition: # Notify any tasks waiting for this iteration to complete
                iteration = self.tasks[handle_id]["iteration"]
                self.tasks[handle_id]["data"] = None
                self.tasks[handle_id]["error"] = None
                self.tasks[handle_id]["done"].set()
                self.worker_completed_iterations[worker_id] = max(self.worker_completed_iterations[worker_id],iteration)
                self.completed_iteration = min(self.worker_completed_iterations)
                self.iteration_condition.notify_all()

        except Exception as exc:
            self._finish_task(handle_id, error=exc)
            
    
    def submit_pull(self, keys=None, start=None, length=None, deps=None, iteration=0):
        dependency_ids = list(deps or [])
        self._validate_dependencies(dependency_ids)

        if keys is not None and (start is not None or length is not None):
            raise ValueError("Provide either sparse keys or a range")

        if keys is not None:
            key_values = list(keys)
            if any(int(k) != k for k in key_values): raise ValueError("Keys must be integers")
            if any(k < 0 or k >= NUM_KEYS for k in key_values):
                raise ValueError("Keys must be within the global key range")
            if any(k < self.start_key or k >= self.end_key for k in key_values):
                raise PartitionMismatchError(f"Server owns keys [{self.start_key}, {self.end_key})")
            selected_keys = np.array(key_values, dtype=np.int64)

        elif start is not None and length is not None:
            if start < 0 or length < 0 or start + length > NUM_KEYS: raise ValueError("Invalid range outside the global key range")
            if start < self.start_key or start + length > self.end_key:
                raise PartitionMismatchError(f"Server owns keys [{self.start_key}, {self.end_key})")
            selected_keys = np.arange(start, start + length, dtype=np.int64)

        elif start is None and length is None:
            selected_keys = np.array([], dtype=np.int64)

        else:
            raise ValueError("Both start and length must be provided")

        handle_id = self._create_task_handle("pull", selected_keys.copy(), iteration)
        self.task_executor.submit(
            self._execute_pull,
            handle_id,
            dependency_ids
        )
        return handle_id
    
    
    def submit_push(self, grads, deps, iteration=0, worker_id=0):
        dependency_ids = list(deps)
        if not dependency_ids: raise ValueError("Push requires at least one dependency")
        if not 0 <= worker_id < NUM_WORKERS: raise ValueError("Invalid worker ID")
        dependency_tasks = self._validate_dependencies(dependency_ids)
        
        pull_dependencies = [
            dep_id
            for dep_id, task in zip(dependency_ids, dependency_tasks)
            if task["type"] == "pull"
        ]
        if len(pull_dependencies) != 1: raise ValueError("Push requires exactly one Pull dependency " "to identify its keys")
        pull_handle_id = pull_dependencies[0]
        grads = np.asarray(grads, dtype=np.float64)
        if grads.ndim != 1: raise ValueError("Gradients must be a one-dimensional array")
        pull_task = next(
            task for dep_id, task in zip(dependency_ids, dependency_tasks)
            if dep_id == pull_handle_id
        )
        if len(grads) != len(pull_task["keys"]): raise ValueError("Gradient count does not match the pulled keys")
        
        handle_id = self._create_task_handle("push", iteration=iteration)
        with self.lock: self.tasks[handle_id]["worker_id"] = worker_id
        self.task_executor.submit(
            self._execute_push,
            handle_id,
            dependency_ids,
            pull_handle_id,
            grads
        )
        return handle_id
    
    
    def wait_task(self, handle_id):
        with self.lock: task_info = self.tasks.get(handle_id)
        if task_info is None: raise KeyError(f"Unknown task handle {handle_id}")
        task_info["done"].wait()
        with self.lock:
            error = task_info["error"]
            data = task_info["data"]
            task_type = task_info["type"]
        if error: raise RuntimeError(f"Task {handle_id} failed: {error}") from error
        return data if task_type == "pull" else None # Pull tasks return weights; Push tasks return None.