"""Persistent ChromaDB vector database wrapper for papers and images."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np

from .config import DEFAULT_DB_DIR


class MultimodalVectorStore:
    """Manages persistent ChromaDB collections for literature chunks and image embeddings."""

    def __init__(self, db_dir: Path = DEFAULT_DB_DIR) -> None:
        self.db_dir = Path(db_dir).resolve()
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.db_dir))
        self.papers = self.client.get_or_create_collection(
            name="papers_collection",
            metadata={"hnsw:space": "cosine"},
        )
        self.images = self.client.get_or_create_collection(
            name="images_collection",
            metadata={"hnsw:space": "cosine"},
        )

    def delete_paper_by_filename(self, filename: str) -> None:
        """Remove existing chunks for a paper before re-indexing or moving."""
        try:
            if self.papers.count() == 0:
                return
            existing = self.papers.get(where={"filename": filename}, include=[])
            ids = existing.get("ids") or []
            if ids:
                self.papers.delete(ids=ids)
        except Exception:
            pass

    def upsert_paper_chunks(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        if not ids:
            return
        batch_size = 200
        emb_list = embeddings.tolist()
        for i in range(0, len(ids), batch_size):
            self.papers.upsert(
                ids=ids[i : i + batch_size],
                embeddings=emb_list[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

    def query_papers(
        self,
        query_embedding: np.ndarray,
        n_results: int = 25,
        topic_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        total = self.papers.count()
        if total == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        k = min(n_results, total)
        kwargs: Dict[str, Any] = {
            "query_embeddings": query_embedding.tolist(),
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if topic_filter:
            kwargs["where"] = {"topic": topic_filter}
        return self.papers.query(**kwargs)

    def upsert_images(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> None:
        if not ids:
            return
        batch_size = 200
        emb_list = embeddings.tolist()
        for i in range(0, len(ids), batch_size):
            self.images.upsert(
                ids=ids[i : i + batch_size],
                embeddings=emb_list[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

    def query_images(
        self, query_embedding: np.ndarray, n_results: int = 5
    ) -> Dict[str, Any]:
        total = self.images.count()
        if total == 0:
            return {"ids": [[]], "metadatas": [[]], "distances": [[]]}
        k = min(n_results, total)
        return self.images.query(
            query_embeddings=query_embedding.tolist(),
            n_results=k,
            include=["metadatas", "distances"],
        )

    def stats(self) -> Dict[str, Any]:
        paper_chunks = self.papers.count()
        unique_papers = set()
        topic_counts: Dict[str, int] = {}
        if paper_chunks > 0:
            res = self.papers.get(include=["metadatas"])
            seen_per_file = {}
            for meta in res.get("metadatas") or []:
                fn = meta.get("filename", "")
                if fn:
                    unique_papers.add(fn)
                    seen_per_file[fn] = meta.get("topic", "Uncategorized")
            for topic in seen_per_file.values():
                topic_counts[topic] = topic_counts.get(topic, 0) + 1

        return {
            "db_dir": str(self.db_dir),
            "paper_count": len(unique_papers),
            "paper_chunk_count": paper_chunks,
            "paper_topics": topic_counts,
            "image_count": self.images.count(),
        }
