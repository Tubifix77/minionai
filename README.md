# MinionAI

**Can a swarm of tiny language models outperform a single larger one — if the orchestrator is smart enough?**

MinionAI is an experimental testbench that answers this question with empirical data. It pipelines 0.6B–1.5B parameter models through a deterministic task chunker, runs them against objective code verification (compile + pytest), and escalates to larger models only when the minions fail.

## The Answer

**Yes, but only within a specific complexity band.**

| Task Level | Complexity | Minimum Model | Swarm vs Baseline |
|---|---|---|---|
| Level 1 | Reverse a string | qwen2.5-coder:1.5b | **Swarm wins** — 0.35s vs 0.44s |
| Level 2 | CSV reader (2 functions) | qwen2.5-coder:1.5b | **Swarm wins** — 5s vs 77s, zero retries |
| Level 3 | FizzBuzz + tests | qwen3:8b (escalated) | Baseline wins — escalation cost too high |

The sweet spot is **multi-function tasks where each function is individually simple** but they need to cooperate. Below that, any model works. Above that (conditional logic with 3+ branches), tiny models fail regardless of chunking.

## Key Discoveries

1. **The chunker matters more than the models.** A deterministic Python chunker that splits tasks into atomic pieces is 100% reliable and free. An LLM planner (0.6B) was non-deterministic and unreliable. The intelligence lives in the pipeline design, not in any model.

2. **Regen beats debug.** When code fails tests, regenerating from scratch with a bigger model works. Sending broken code with "fix this" fails — the model anchors to the wrong solution.

3. **Per-function context extraction is critical.** The chunker must analyze each function's local context, not the whole task description. "list of header strings" near `read_csv` doesn't mean it needs a list-building helper — it means it returns a list.

4. **The 1.5B ceiling is conditional logic.** qwen2.5-coder:1.5b can write functions, parse data, and use libraries. It cannot write correct if/elif chains with 3+ branches or self-correct from test errors.

5. **Non-determinism is a feature.** The same 1.5B model sometimes produces correct FizzBuzz and sometimes doesn't. The escalation ladder exploits this: try cheap first, escalate only on failure.

## Architecture

```
User Task
    │
    ▼
Deterministic Chunker (Python, no LLM)
    │  Splits task into atomic subtasks
    │  Per-function context extraction
    │  Helper/wrapper splitting for loops
    ▼
Coder Minion (qwen2.5-coder:1.5b)
    │  One call per subtask, sequential
    │  Prior outputs passed as context
    ▼
Verifier (py_compile + pytest, no LLM)
    │  Objective pass/fail
    ▼
Escalating Regen (if tests fail)
    │  1.5b → qwen3:8b → qwen2.5-coder:7b
    │  Fresh generation, not debug-fixing
    ▼
Result + Benchmark Data
```

### Backend Abstraction (Fowler's Seam)

All model communication goes through a `MinionBackend` interface. The current `OllamaBackend` is sequential (one GPU constraint). Adding API backends (OpenAI, Gemini, Grok, Mistral free tiers) or multi-GPU support requires only a new backend class — zero orchestrator changes.

## Profiler-Informed Design

Model assignments are based on empirical behavioral profiles from the [LLM Profiler](https://github.com/Tubifix77/llm-profiler):

| Model | Profiled Strength | Profiled Weakness | Role in MinionAI |
|---|---|---|---|
| qwen2.5-coder:1.5b | Accurate counting, finds bugs, proper error handling | Breaks JSON after turn 1, can't do 3+ branch conditionals | Primary coder |
| qwen3:0.6b | Best JSON format persistence across 5 turns | Leaks /think tags, hallucinates on ambiguous prompts | Replaced by deterministic chunker |
| qwen2.5-coder:0.5b | Fast | Can't count, abandons format, confabulates | Cut from roster |
| qwen3:8b | Reasoning capability | Slower, model swap overhead | Escalation target (minimum viable for conditionals) |

## Usage

```bash
# Install
pip install requests pytest

# Run swarm on a task
python main.py level1_reverse

# Run swarm + baseline comparison
python main.py level2_csv_reader --baseline qwen2.5-coder:7b

# Run all levels
python main.py level1_reverse --baseline qwen2.5-coder:7b
python main.py level2_csv_reader --baseline qwen2.5-coder:7b
python main.py level3_func_and_tests --baseline qwen2.5-coder:7b
```

Requires [Ollama](https://ollama.ai) running locally with models pulled:

```bash
ollama pull qwen2.5-coder:1.5b
ollama pull qwen3:8b
ollama pull qwen2.5-coder:7b
```

## Project Structure

```
minionai/
├── main.py              # CLI entry point
├── orchestrator.py      # Pipeline: chunk → code → verify → escalate
├── chunker.py           # Deterministic task decomposition
├── coder.py             # Coder minion interface
├── planner.py           # LLM planner (deprecated, kept for reference)
├── verifier.py          # py_compile + pytest verification
├── benchmarker.py       # Timing and metrics collection
├── backends/
│   ├── base.py          # MinionBackend abstract interface
│   └── ollama.py        # OllamaBackend (sequential)
├── tasks/               # Test task definitions (JSON)
├── benchmarks/          # Run results (JSON)
└── requirements.txt
```

## Architecture Evolution

| Version | Change | Outcome |
|---|---|---|
| v1 | LLM planner (0.6b) | Non-deterministic, unreliable |
| v2 | Deterministic chunker | Regex too narrow, missed functions |
| v3 | Broad function detection + per-function context | Level 2 passes |
| v4 | Test-driven debug retry | Model can't self-fix logic bugs |
| v5 | Escalating debug (broken code to bigger model) | Bigger model anchors to wrong solution |
| **v6** | **Escalating regen (fresh generation)** | **All levels pass** |

## Hardware

- GPU: NVIDIA RTX 3080 (10GB VRAM)
- Constraint: One Ollama call at a time, strictly sequential
- All inference local, no cloud APIs

## Lineage

This project builds on the [LLM Profiler](https://github.com/Tubifix77/llm-profiler) — behavioral profiles informed every model routing decision in MinionAI.

## License

MIT
