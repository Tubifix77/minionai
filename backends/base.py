"""Backend interface — the seam.
All minion communication goes through
this. Add new backends (API, multi-GPU)
by subclassing MinionBackend."""

from abc import ABC, abstractmethod


class MinionBackend(ABC):
    """Abstract interface for LLM
    backends."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def supports_parallel(self) -> bool: ...

    @abstractmethod
    def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.3,
    ) -> dict:
        """Send messages, return
        {"text": str, "tokens_in": int,
         "tokens_out": int,
         "elapsed": float}"""
        ...
