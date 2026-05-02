"""Planner minion — decomposes tasks
into the smallest possible subtasks
using qwen3:0.6b."""

import json
import re

MODEL = "qwen3:0.6b"
TEMP = 0.5

PROMPT_TPL = (
    "Break this coding task into"
    " the SMALLEST possible"
    " subtasks. Each function must"
    " do ONLY ONE simple thing.\n\n"
    "Rules:\n"
    "- Each function does ONE"
    " operation only\n"
    "- Split logic into a helper"
    " for ONE item, then a wrapper"
    " that loops over it\n"
    "- Prefer 3-5 line functions\n"
    "- The LAST subtask must be the"
    " main function that the user"
    " asked for — it calls the"
    " helpers to produce the"
    " final result\n"
    "- More subtasks is better"
    " than fewer\n\n"
    "Return ONLY a JSON array.\n"
    "Each object must have:\n"
    '- "id": integer from 1\n'
    '- "type": "write_function"'
    ' or "write_test"\n'
    '- "description": what to code\n'
    '- "func_name": function name\n'
    '- "params": parameter string\n'
    '- "depends_on": list of ids\n'
    "\nTask: {task}\n\n"
    "Return ONLY the JSON array."
)


def strip_think(text):
    return re.sub(
        r"<think>.*?</think>",
        "", text, flags=re.DOTALL
    ).strip()


def extract_json(text):
    text = strip_think(text)
    text = re.sub(
        r"```(?:json)?\s*\n?",
        "", text
    ).strip().rstrip("`").strip()
    s = text.find("[")
    e = text.rfind("]")
    if s == -1 or e == -1:
        return None
    try:
        return json.loads(
            text[s:e + 1])
    except json.JSONDecodeError:
        return None


def validate_plan(plan):
    if not isinstance(plan, list):
        return False
    if len(plan) == 0:
        return False
    need = {"id", "type",
             "description"}
    for item in plan:
        if not isinstance(item, dict):
            return False
        if not need.issubset(
                item.keys()):
            return False
    return True


def plan_task(backend,
              description,
              max_retries=2):
    prompt = PROMPT_TPL.format(
        task=description)
    msgs = [{"role": "user",
             "content": prompt}]
    retries = 0
    for attempt in range(
            1 + max_retries):
        r = backend.chat(
            MODEL, msgs, TEMP)
        plan = extract_json(
            r["text"])
        if plan and validate_plan(
                plan):
            return {
                "plan": plan,
                "raw": r["text"],
                "tokens_in":
                    r["tokens_in"],
                "tokens_out":
                    r["tokens_out"],
                "elapsed":
                    r["elapsed"],
                "model": MODEL,
                "retries": retries,
            }
        retries += 1
        msgs = [{"role": "user",
            "content":
            "Return ONLY a JSON array."
            " No text. No markdown.\n\n"
            f"Task: {description}"}]
    return None
