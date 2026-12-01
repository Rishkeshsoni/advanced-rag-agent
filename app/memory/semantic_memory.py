"""Long-term semantic memory integration using Mem0 for user fact extraction and persona adaptation."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from configs.settings import Settings


class SemanticMemoryManager:
    """Manages persistent per-user semantic facts via Mem0."""

    def __init__(
        self,
        settings: Settings,
        memory_client: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self._memory_client = memory_client

    def _get_client(self) -> Optional[Any]:
        if self._memory_client is not None:
            return self._memory_client

        if not self.settings.openai_api_key:
            return None

        os.environ.setdefault("OPENAI_API_KEY", self.settings.openai_api_key)
        from mem0 import Memory

        config = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "mem0_user_memories",
                    "path": self.settings.mem0_storage_path,
                },
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": self.settings.openai_llm_model,
                    "temperature": 0.0,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": self.settings.openai_embedding_model,
                },
            },
        }
        self._memory_client = Memory.from_config(config)
        return self._memory_client

    @staticmethod
    def _normalize_memories(raw: Any) -> List[Dict[str, Any]]:
        """Normalize Mem0 get_all/search responses into a consistent list of dicts."""
        if raw is None:
            return []
        items = raw.get("results", []) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                text = item.get("memory") or item.get("text") or item.get("data", "")
                if text:
                    normalized.append(
                        {
                            "id": str(item.get("id", f"mem-{idx}")),
                            "memory": str(text),
                            "metadata": item.get("metadata") or {},
                        }
                    )
            elif isinstance(item, str) and item.strip():
                normalized.append({"id": f"mem-{idx}", "memory": item.strip(), "metadata": {}})
        return normalized

    def get_user_memories(self, user_id: str) -> List[Dict[str, Any]]:
        """Return all persisted semantic facts for a user."""
        client = self._get_client()
        if client is None:
            return []
        raw = client.get_all(user_id=user_id)
        return self._normalize_memories(raw)

    def search_memories(self, user_id: str, query: str, limit: int = 5) -> List[str]:
        """Retrieve relevant semantic memory strings for persona adaptation."""
        client = self._get_client()
        if client is None:
            return []

        # Combine semantic search with full profile facts so style preferences are never missed
        facts: List[str] = []
        seen: set[str] = set()

        try:
            searched = self._normalize_memories(client.search(query=query, user_id=user_id, limit=limit))
        except Exception:
            searched = []

        for item in searched:
            text = item["memory"]
            if text not in seen:
                seen.add(text)
                facts.append(text)

        for item in self.get_user_memories(user_id):
            text = item["memory"]
            if text not in seen:
                seen.add(text)
                facts.append(text)

        return facts[:limit]

    def extract_and_save(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str = "",
    ) -> List[Dict[str, Any]]:
        """Extract user facts/preferences from the interaction and persist them in Mem0."""
        client = self._get_client()
        if client is None:
            return []

        messages = [{"role": "user", "content": user_message}]
        if assistant_message:
            messages.append({"role": "assistant", "content": assistant_message})

        result = client.add(
            messages,
            user_id=user_id,
            metadata={"session_id": session_id},
        )
        return self._normalize_memories(result)

    @staticmethod
    def format_persona_prompt(memories: List[str]) -> str:
        """Build a system prompt section injecting persisted user preferences."""
        if not memories:
            return "No prior user preferences recorded. Provide clear, helpful, accurate responses."
        bullets = "\n".join(f"- {fact}" for fact in memories)
        return (
            "Persisted User Semantic Profile (you MUST strictly adapt your language, tone, "
            "and formatting to satisfy these preferences, e.g., if the user prefers brief, "
            "code-only responses in a specific language, output ONLY the code block without "
            "extra prose):\n"
            f"{bullets}"
        )
