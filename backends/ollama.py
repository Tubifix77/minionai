"""Ollama backend — sequential,
localhost only."""

import json
import time
import requests
from .base import MinionBackend

OLLAMA = "http://localhost:11434"

class OllamaBackend(MinionBackend):

    @property
    def name(self) -> str:
        return "ollama-local"

    @property
    def supports_parallel(self) -> bool:
        return False

    def chat(self, model, messages,
             temperature=0.3):
        t0 = time.perf_counter()
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature
            },
        }
        tokens_out = 0
        chunks = []
        with requests.post(
            f"{OLLAMA}/api/chat",
            json=payload,
            stream=True,
            timeout=120,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                tok = d.get(
                    "message", {}
                ).get("content", "")
                if tok:
                    chunks.append(tok)
                    tokens_out += 1
                if d.get("done"):
                    break
        elapsed = time.perf_counter() - t0
        text = "".join(chunks)
        # Estimate input tokens roughly
        tin = sum(
            len(m["content"]) // 4
            for m in messages
        )
        return {
            "text": text,
            "tokens_in": tin,
            "tokens_out": tokens_out,
            "elapsed": round(elapsed, 3),
        }
