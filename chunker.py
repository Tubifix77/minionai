"""Deterministic chunker v3 —
broader function detection with
per-function context extraction."""

import re

# Broad match: any word(params)
# that looks like a function
FUNC_RAW_RE = re.compile(
    r"\b([a-z_]\w*)\s*\("
    r"([^)]*)\)",
)

# Words that look like func calls
# but aren't
NOT_FUNCS = {
    "of", "to", "from", "in",
    "is", "as", "at", "by",
    "or", "if", "for", "str",
    "int", "list", "tuple",
    "that", "with", "the",
    "using", "use",
}

TEST_RE = re.compile(
    r"(?:write|create|add|then"
    r"|also)\s+(?:pytest\s+)?tests?",
    re.IGNORECASE,
)

LOOP_HINTS = [
    "for each", "for every",
    "from 1 to", "from 0 to",
    "returns a list by",
]


def find_funcs(text):
    """Find function signatures,
    filtering false positives."""
    found = []
    for m in FUNC_RAW_RE.finditer(
            text):
        name = m.group(1)
        params = m.group(2)
        if name in NOT_FUNCS:
            continue
        # Skip if params look like
        # natural language (too long)
        if len(params) > 40:
            continue
        found.append(
            (name, params, m.start()))
    return found


def extract_func_context(text,
                         funcs,
                         idx):
    """Extract text from this
    function to the next one."""
    pos = funcs[idx][2]
    if idx + 1 < len(funcs):
        end = funcs[idx + 1][2]
    else:
        end = len(text)
    return text[pos:end].strip()


def needs_split(ctx):
    low = ctx.lower()
    return any(h in low
               for h in LOOP_HINTS)


def make_helper_pair(fname,
                     params, ctx):
    helper = f"_{fname}_one"
    h_desc = (
        f"takes a single integer i"
        f" and returns one result."
        f" Logic: {ctx}")
    w_desc = (
        f"takes {params} and returns"
        f" a list by calling"
        f" {helper}(i) for each i"
        f" from 1 to {params}")
    return [
        {"type": "write_function",
         "description": h_desc,
         "func_name": helper,
         "params": "i: int",
         "depends_on": []},
        {"type": "write_function",
         "description": w_desc,
         "func_name": fname,
         "params": params,
         "depends_on": ["prev"]},
    ]


def chunk_task(description):
    raw = []
    funcs = find_funcs(description)
    if not funcs:
        raw.append({
            "type": "write_function",
            "description":
                description,
            "func_name": None,
            "params": None,
            "depends_on": [],
        })
    else:
        for i, (fname, params,
                 _) in enumerate(
                funcs):
            ctx = extract_func_context(
                description,
                funcs, i)
            if needs_split(ctx):
                raw.extend(
                    make_helper_pair(
                        fname, params,
                        ctx))
            else:
                raw.append({
                    "type":
                        "write_function",
                    "description":
                        ctx,
                    "func_name":
                        fname,
                    "params": params,
                    "depends_on": [],
                })

    if TEST_RE.search(description):
        raw.append({
            "type": "write_test",
            "description":
                "write pytest tests",
            "func_name": None,
            "params": None,
            "depends_on": ["all"],
        })

    result = []
    for i, st in enumerate(raw):
        st["id"] = i + 1
        deps = st["depends_on"]
        if deps == ["prev"]:
            st["depends_on"] = [i]
        elif deps == ["all"]:
            st["depends_on"] = list(
                range(1, i + 1))
        result.append(st)
    return result
