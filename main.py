"""MinionAI — small model swarm
testbench.

Usage:
  python main.py <task> [--baseline MODEL]
"""

import json
import sys
from pathlib import Path

from backends import OllamaBackend
from coder import extract_code
from orchestrator import run_pipeline
from verifier import verify
from benchmarker import (
    RunMetrics, save_benchmark
)

TASKS = Path(__file__).parent / "tasks"


def load_task(name):
    p = TASKS / f"{name}.json"
    if not p.exists():
        print(f"Task not found: {p}")
        sys.exit(1)
    return json.loads(
        p.read_text(encoding="utf-8"))


def run_swarm(task, backend):
    """Orchestrated pipeline with
    test-driven debug retries."""
    m = RunMetrics(
        task["name"], "swarm")
    tc = task.get("test_code")
    code = run_pipeline(
        backend,
        task["description"], m,
        test_code=tc)
    if code is None:
        print("  Pipeline FAILED")
        m.log_verification(
            {"syntax": {"ok": False,
             "error": "pipeline fail"
             }})
        return m.finalize()
    # Final verification for the
    # official result record
    print("\n  Final verify...")
    v = verify(code, tc)
    m.log_verification(v)
    data = m.finalize()
    data["code"] = code
    return data


def run_baseline(task, backend,
                 model):
    """Single model, one shot."""
    m = RunMetrics(
        task["name"], "baseline")
    prompt = task.get(
        "baseline_prompt",
        task["description"]
        + " Return ONLY the code.")
    print(f"  Baseline: {model}")
    r = backend.chat(
        model,
        [{"role": "user",
          "content": prompt}],
        0.3)
    code = extract_code(r["text"])
    m.log_call(model,
               "baseline", r)
    print(f"    -> {len(code)} chars,"
          f" {r['elapsed']}s")
    print("\n  Verifying...")
    v = verify(code,
               task.get("test_code"))
    m.log_verification(v)
    data = m.finalize()
    data["code"] = code
    return data


def print_result(data):
    v = data.get("verification", {})
    syn = v.get("syntax", {})
    imp = v.get("imports", {})
    tst = v.get("tests", {})
    ok = syn.get("ok", False)
    print(f"\n  === {data['mode'].upper()}"
          f" RESULT ===")
    print(f"  Syntax:  "
          f"{'PASS' if ok else 'FAIL'}")
    if imp:
        print(f"  Import:  "
              f"{'PASS' if imp['ok'] else 'FAIL'}")
    if tst:
        print(f"  Tests:   "
              f"{tst['passed']} passed,"
              f" {tst['failed']} failed")
    print(f"  Time:    "
          f"{data['wall_clock']}s total"
          f" ({data['inference_time']}s"
          f" inference)")
    print(f"  Calls:   "
          f"{data['minion_calls']}")
    print(f"  Tokens:  "
          f"{data['tokens_in']} in,"
          f" {data['tokens_out']} out")
    print(f"  Retries: "
          f"{data['retries']}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    task_name = sys.argv[1]
    baseline_model = None
    if "--baseline" in sys.argv:
        i = sys.argv.index(
            "--baseline")
        baseline_model = (
            sys.argv[i + 1])
    task = load_task(task_name)
    backend = OllamaBackend()
    print(f"\nMinionAI | "
          f"Task: {task_name}\n")

    print("SWARM RUN:")
    swarm = run_swarm(task, backend)
    print_result(swarm)
    p = save_benchmark(swarm)
    print(f"  Saved:   {p.name}")

    if baseline_model:
        print(f"\nBASELINE RUN:")
        base = run_baseline(
            task, backend,
            baseline_model)
        print_result(base)
        p2 = save_benchmark(base)
        print(f"  Saved:   {p2.name}")


if __name__ == "__main__":
    main()
