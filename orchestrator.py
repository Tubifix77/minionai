"""Orchestrator — the pipeline
engine. Deterministic chunking,
tiny coders, escalating regen."""

from chunker import chunk_task
from coder import (
    code_task, debug_task
)
from verifier import (
    check_syntax, verify
)
from benchmarker import RunMetrics

# Escalation: regen from scratch
# with increasingly bigger models
ESCALATION = [
    "qwen2.5-coder:1.5b",
    "qwen3:8b",
    "qwen2.5-coder:7b",
]


def resolve_deps(plan):
    done = set()
    ordered = []
    remaining = list(plan)
    while remaining:
        progressed = False
        for st in list(remaining):
            deps = st.get(
                "depends_on", [])
            if all(d in done
                   for d in deps):
                ordered.append(st)
                done.add(st["id"])
                remaining.remove(st)
                progressed = True
        if not progressed:
            ordered.extend(remaining)
            break
    return ordered


def assemble(outputs, ordered):
    return "\n\n".join(
        outputs[s["id"]]
        for s in ordered
        if s["id"] in outputs
        and s["type"] != "write_test"
    )


def code_subtasks(backend, ordered,
                  metrics,
                  model=None):
    """Code all subtasks, return
    outputs dict. Uses model
    override if specified."""
    outputs = {}
    for st in ordered:
        sid = st["id"]
        desc = st["description"]
        fn = st.get("func_name")
        params = st.get("params")
        ctx = None
        if outputs:
            prior = "\n\n".join(
                outputs[k]
                for k in sorted(
                    outputs.keys()))
            ctx = (
                "These functions"
                " already exist:\n"
                + prior + "\n\n"
                "Write the next"
                " function to work"
                " with them.")
        r = code_task(
            backend, desc,
            func_name=fn,
            params=params,
            constraints=ctx,
            model=model)
        metrics.log_call(
            r["model"],
            st["type"], r)
        syn = check_syntax(
            r["code"])
        if syn["ok"]:
            outputs[sid] = r["code"]
            print(f"    [{sid}] OK"
                  f" ({r['elapsed']}s)"
                  f" [{r['model']}]")
        else:
            print(f"    [{sid}]"
                  " syntax FAIL")
            outputs[sid] = (
                f"# FAILED: {desc}")
    return outputs


def run_pipeline(backend, task_desc,
                 metrics,
                 test_code=None):
    """Chunk -> code -> test ->
    escalate by regen if fail."""
    plan = chunk_task(task_desc)
    print(f"  Chunked: {len(plan)}"
          f" subtasks")
    for s in plan:
        print(f"    [{s['id']}]"
              f" {s['type']}:"
              f" {s.get('func_name','?')}")
    ordered = resolve_deps(plan)

    # Try minions first (no model
    # override = default 1.5b),
    # then escalate with full regen
    for esc_model in [None] + ESCALATION:
        label = esc_model or "minion"
        if esc_model:
            metrics.log_retry()
            print(f"\n  REGEN with"
                  f" {esc_model}")
        outputs = code_subtasks(
            backend, ordered,
            metrics,
            model=esc_model)
        assembled = assemble(
            outputs, ordered)
        if not test_code:
            return assembled
        v = verify(assembled,
                   test_code)
        tst = v.get("tests", {})
        if tst.get("ok", False):
            print(f"  Tests PASS"
                  f" [{label}]")
            return assembled
        p = tst.get("passed", 0)
        f = tst.get("failed", 0)
        print(f"  Tests FAIL"
              f" [{label}]"
              f" {p}p/{f}f")

    print("  FAIL after full"
          " escalation")
    return assembled
