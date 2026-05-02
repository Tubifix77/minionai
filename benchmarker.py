"""Benchmarker — timing and metrics
collection for pipeline runs."""

import json
import time
from pathlib import Path
from datetime import datetime

BENCH_DIR = (
    Path(__file__).parent / "benchmarks"
)
BENCH_DIR.mkdir(exist_ok=True)


class RunMetrics:
    """Collects metrics for one
    pipeline run."""

    def __init__(self, task_name: str,
                 mode: str):
        self.task = task_name
        self.mode = mode  # "swarm"|"baseline"
        self.t0 = time.perf_counter()
        self.calls = []
        self.retries = 0
        self.verification = None

    def log_call(self, model: str,
                 role: str,
                 result: dict):
        """Record one LLM call."""
        self.calls.append({
            "model": model,
            "role": role,
            "tokens_in": result["tokens_in"],
            "tokens_out":
                result["tokens_out"],
            "elapsed": result["elapsed"],
        })

    def log_retry(self):
        self.retries += 1

    def log_verification(self, v: dict):
        self.verification = v

    def finalize(self) -> dict:
        elapsed = round(
            time.perf_counter() - self.t0,
            3,
        )
        inf_time = round(
            sum(c["elapsed"]
                for c in self.calls), 3
        )
        return {
            "task": self.task,
            "mode": self.mode,
            "wall_clock": elapsed,
            "inference_time": inf_time,
            "overhead": round(
                elapsed - inf_time, 3),
            "tokens_in": sum(
                c["tokens_in"]
                for c in self.calls),
            "tokens_out": sum(
                c["tokens_out"]
                for c in self.calls),
            "minion_calls": len(
                self.calls),
            "retries": self.retries,
            "verification":
                self.verification,
            "calls": self.calls,
            "timestamp":
                datetime.now().isoformat(),
        }


def save_benchmark(data: dict):
    """Append a run to the log."""
    ts = datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    name = (f"{data['task']}_"
            f"{data['mode']}_{ts}.json")
    p = BENCH_DIR / name
    p.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    return p
