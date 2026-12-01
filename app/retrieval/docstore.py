"""Local persistent JSON-backed store for parent document nodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from langchain_core.documents import Document


class ParentDocumentStore:
    """Stores full parent documents keyed by parent_id on local disk."""

    def __init__(self, storage_path: str | Path) -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._store: Dict[str, Dict] = self._load()

    def _load(self) -> Dict[str, Dict]:
        if not self.storage_path.exists():
            return {}
        try:
            with self.storage_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
                return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _persist(self) -> None:
        with self.storage_path.open("w", encoding="utf-8") as fh:
            json.dump(self._store, fh, ensure_ascii=False, indent=2)

    def mset(self, items: Iterable[tuple[str, Document]]) -> None:
        """Persist multiple (parent_id, Document) pairs."""
        for parent_id, doc in items:
            self._store[parent_id] = {
                "page_content": doc.page_content,
                "metadata": dict(doc.metadata),
            }
        self._persist()

    def get(self, parent_id: str) -> Optional[Document]:
        """Retrieve a single parent Document by ID."""
        entry = self._store.get(parent_id)
        if not entry:
            return None
        return Document(
            page_content=entry["page_content"],
            metadata=dict(entry.get("metadata", {})),
        )

    def mget(self, parent_ids: Iterable[str]) -> List[Optional[Document]]:
        """Retrieve multiple parent Documents in the order of parent_ids."""
        return [self.get(pid) for pid in parent_ids]

    def count(self) -> int:
        """Return total number of stored parent documents."""
        return len(self._store)

    def clear(self) -> None:
        """Remove all stored parent documents."""
        self._store.clear()
        self._persist()
