"""Persist labelled decisions and retrieve similar cases for the router."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

EMBED_MODEL = os.environ.get("STACKSCOUT_EMBED", "embeddinggemma")
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "memory.json"


def describe(f: dict) -> str:
    return (f"{f.get('n_shots')} shots, {f.get('sharp_shots')} sharp, {f.get('blurry_shots')} blurry, "
            f"coverage {f.get('coverage')}, {f.get('jumps')} large jumps, max jump {f.get('max_jump')}")


class DecisionMemory:
    def __init__(self, path: Path | None = DEFAULT_PATH):
        self.path = Path(path) if path is not None else None
        self.embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        self.store = InMemoryVectorStore(self.embeddings)

    def _load(self) -> InMemoryVectorStore:
        if self.path is None:
            return self.store
        if self.path.exists():
            return InMemoryVectorStore.load(str(self.path), self.embeddings)
        return InMemoryVectorStore(self.embeddings)

    def recall(self, features: dict, k: int = 3) -> str:
        store = self._load()
        if not store.store:
            return "none yet"
        docs = store.similarity_search(describe(features), k=min(k, len(store.store)))
        return "\n".join(
            f"- {d.page_content} -> {d.metadata['route']} ({d.metadata['source']})"
            + (f" (note: {d.metadata['note']})" if d.metadata.get("note") else "")
            for d in docs
        )

    def remember(self, features: dict, route: str, source: str = "agent", *, note: str = "") -> None:
        metadata = {"route": route, "source": source, "features": json.dumps(features), "note": note}
        texts = [describe(features)]
        if self.path is None:
            self.store.add_texts(texts, metadatas=[metadata])
            return

        with FileLock(f"{self.path}.lock", timeout=30):
            store = self._load()
            store.add_texts(texts, metadatas=[metadata])
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as file:
                temporary_path = Path(file.name)
            try:
                store.dump(str(temporary_path))
                temporary_path.replace(self.path)
            finally:
                temporary_path.unlink(missing_ok=True)
