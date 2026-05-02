"""Coder minion — sends atomic coding
tasks to small models and parses
fenced code from response.

Debug tasks can use a bigger model
(escalation for test-driven retry).
"""

import re

DEFAULT_MODEL = "qwen2.5-coder:1.5b"
TEMP = 0.3

FENCE_RE = re.compile(
    r"```(?:python)?\s*\n(.*?)```",
    re.DOTALL,
)


def extract_code(text):
    """Pull code from fenced blocks."""
    # Strip thinking tags first
    text = re.sub(
        r"<think>.*?</think>",
        "", text, flags=re.DOTALL
    ).strip()
    m = FENCE_RE.findall(text)
    if m:
        return "\n\n".join(m).strip()
    return text.strip()


def build_prompt(description,
                 func_name=None,
                 params=None,
                 constraints=None):
    parts = [f"Write a Python function"
             f" that {description}."]
    if func_name:
        parts.append(
            f"Name it `{func_name}`.")
    if params:
        parts.append(
            f"Parameters: {params}.")
    if constraints:
        parts.append(constraints)
    parts.append(
        "Return ONLY the code,"
        " no explanation.")
    return " ".join(parts)


def code_task(backend, description,
              func_name=None,
              params=None,
              constraints=None,
              model=None):
    """Send one coding task."""
    mdl = model or DEFAULT_MODEL
    prompt = build_prompt(
        description, func_name,
        params, constraints)
    msgs = [{"role": "user",
             "content": prompt}]
    r = backend.chat(mdl, msgs, TEMP)
    code = extract_code(r["text"])
    return {
        "code": code,
        "raw": r["text"],
        "tokens_in": r["tokens_in"],
        "tokens_out": r["tokens_out"],
        "elapsed": r["elapsed"],
        "model": mdl,
    }


def debug_task(backend, broken_code,
               test_output,
               model=None):
    """Feed broken code + test error
    to a model for fixing.
    Model can be escalated to a
    bigger one than the coder."""
    mdl = model or DEFAULT_MODEL
    err = test_output[:500]
    prompt = (
        "This code has a bug.\n\n"
        f"```python\n{broken_code}\n"
        f"```\n\n"
        "The test output:\n"
        f"```\n{err}\n```\n\n"
        "Fix the code. Return ONLY"
        " the corrected Python code,"
        " no explanation."
    )
    msgs = [{"role": "user",
             "content": prompt}]
    r = backend.chat(mdl, msgs, TEMP)
    code = extract_code(r["text"])
    return {
        "code": code,
        "raw": r["text"],
        "tokens_in": r["tokens_in"],
        "tokens_out": r["tokens_out"],
        "elapsed": r["elapsed"],
        "model": mdl,
    }
