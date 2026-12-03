"""Vector memory (R6): past routing decisions, kept across series and across runs.

Every decision (and every answer the biologist gives in the human-in-the-loop step) is embedded
with an open embedding model through Ollama and stored in a LangChain vector store, saved to
memory.json. Before routing a new series, the router retrieves the k most similar past
decisions and sees them in its prompt.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

EMBED_MODEL = os.environ.get("STACKSCOUT_EMBED", "embeddinggemma")
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "memory.json"


def describe(f: dict) -> str:
    return (f"{f.get('n_shots')} shots, {f.get('sharp_shots')} sharp, {f.get('blurry_shots')} blurry, "
            f"coverage {f.get('coverage')}, {f.get('jumps')} large jumps, max jump {f.get('max_jump')}")


class DecisionMemory:
    def __init__(self, path: Path | None = DEFAULT_PATH):
        self.path = path
        emb = OllamaEmbeddings(model=EMBED_MODEL)
        if path and Path(path).exists():
            self.store = InMemoryVectorStore.load(str(path), emb)
        else:
            self.store = InMemoryVectorStore(emb)
        self.n = len(self.store.store)

    def recall(self, features: dict, k: int = 3) -> str:
        if self.n == 0:
            return "none yet"
        docs = self.store.similarity_search(describe(features), k=min(k, self.n))
        return "\n".join(f"- {d.page_content} -> {d.metadata['route']} ({d.metadata['source']})" for d in docs)

    def remember(self, features: dict, route: str, source: str = "agent") -> None:
        self.store.add_texts([describe(features)], metadatas=[{"route": route, "source": source,
                                                               "features": json.dumps(features)}])
        self.n += 1
        if self.path:
            self.store.dump(str(self.path))
