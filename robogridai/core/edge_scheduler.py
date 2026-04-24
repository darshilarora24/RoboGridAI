import time
from typing import Callable, Optional


class EdgeScheduler:
    """
    Real-time inference scheduling for edge environments with latency budgeting
    and per-task callback support.
    """

    def __init__(self, max_latency_ms: int = 50):
        self.max_latency_ms = max_latency_ms
        self.queue: list = []
        self.latency_history: dict = {}
        self._callbacks: dict = {}

    def add_task(self, task_name: str, priority: int = 1, callback: Optional[Callable] = None):
        self.queue.append({"name": task_name, "priority": priority})
        self.queue.sort(key=lambda x: x["priority"], reverse=True)
        if callback is not None:
            self._callbacks[task_name] = callback
        print(f"[{self.__class__.__name__}] Task added: {task_name} (Priority {priority})")

    def run(self):
        while self.queue:
            task = self.queue.pop(0)
            name = task["name"]
            start = time.perf_counter()

            cb = self._callbacks.get(name)
            if cb is not None:
                cb()
            else:
                time.sleep(0.01)

            latency_ms = (time.perf_counter() - start) * 1000
            self.latency_history.setdefault(name, []).append(round(latency_ms, 2))

            if latency_ms > self.max_latency_ms:
                print(
                    f"[{self.__class__.__name__}] Warning: {name} exceeded "
                    f"{self.max_latency_ms}ms (took {latency_ms:.1f}ms)"
                )
            else:
                print(f"[{self.__class__.__name__}] {name} completed in {latency_ms:.1f}ms")

        print(f"[{self.__class__.__name__}] All tasks complete.")

    def avg_latency(self, task_name: str) -> float:
        history = self.latency_history.get(task_name, [])
        return round(sum(history) / len(history), 2) if history else 0.0

    def clear(self):
        self.queue.clear()
        self._callbacks.clear()
