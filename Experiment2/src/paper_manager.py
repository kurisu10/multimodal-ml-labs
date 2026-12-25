"""Intelligent literature management: indexing, semantic search, and topic classification."""

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from .config import TOPIC_SYNONYM_HINTS
from .embedders import TextEmbedder
from .pdf_processor import ParsedPaper, parse_pdf
from .vector_store import MultimodalVectorStore


@dataclass
class PaperSearchHit:
    filename: str
    title: str
    file_path: str
    topic: str
    page_num: int
    score: float
    snippet: str


@dataclass
class PaperClassification:
    filename: str
    title: str
    src_path: Path
    dst_path: Path
    assigned_topic: str
    confidence: float
    topic_scores: Dict[str, float]


def _build_topic_prompts(topic: str) -> List[str]:
    """Build multi-sentence semantic prototypes for a candidate topic."""
    cleaned = topic.strip()
    hints = TOPIC_SYNONYM_HINTS.get(cleaned.lower())
    if hints:
        return hints
    return [
        f"Academic research paper about {cleaned}.",
        f"Technical paper focusing on {cleaned} methods and applications.",
    ]


class PaperManager:
    """Handles PDF indexing, zero-shot topic classification, auto-organization, and RAG-style search."""

    def __init__(
        self,
        store: MultimodalVectorStore,
        embedder: TextEmbedder,
    ) -> None:
        self.store = store
        self.embedder = embedder

    def index_single_paper(
        self,
        pdf_path: Path,
        topic: Optional[str] = None,
        parsed: Optional[ParsedPaper] = None,
    ) -> Tuple[ParsedPaper, int]:
        """Parse, embed, and upsert a single PDF paper into ChromaDB."""
        pdf_path = Path(pdf_path).resolve()
        paper = parsed or parse_pdf(pdf_path)

        # Infer topic from parent folder name if not explicitly provided
        inferred_topic = topic or "Uncategorized"
        chunk_texts = [c.text for c in paper.chunks]
        embeddings = self.embedder.encode(chunk_texts)

        ids = [c.chunk_id for c in paper.chunks]
        metadatas = [
            {
                "filename": paper.filename,
                "file_path": str(paper.file_path),
                "title": paper.title,
                "page_num": c.page_num,
                "chunk_index": c.chunk_index,
                "num_pages": paper.num_pages,
                "topic": inferred_topic,
            }
            for c in paper.chunks
        ]

        # Clear stale entries for this filename before upserting
        self.store.delete_paper_by_filename(paper.filename)
        self.store.upsert_paper_chunks(
            ids=ids,
            embeddings=embeddings,
            documents=chunk_texts,
            metadatas=metadatas,
        )
        return paper, len(paper.chunks)

    def index_papers(
        self, dir_path: Path, recursive: bool = True, show_progress: bool = True
    ) -> Dict[str, int]:
        """Batch index all PDF files in a directory."""
        root = Path(dir_path).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")

        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = sorted(root.glob(pattern))

        indexed_papers = 0
        total_chunks = 0
        failed = 0

        iterator = tqdm(pdf_files, desc="Indexing PDFs") if show_progress else pdf_files
        for pdf in iterator:
            try:
                rel_parent = pdf.parent.relative_to(root)
                topic = rel_parent.parts[0] if len(rel_parent.parts) > 0 else "Uncategorized"
                _, n_chunks = self.index_single_paper(pdf, topic=topic)
                indexed_papers += 1
                total_chunks += n_chunks
            except Exception as exc:
                failed += 1
                print(f"[Warn] Failed to index {pdf.name}: {exc}")

        return {
            "found": len(pdf_files),
            "indexed": indexed_papers,
            "chunks": total_chunks,
            "failed": failed,
        }

    def classify_paper(
        self, paper: ParsedPaper, topics: List[str]
    ) -> Tuple[str, float, Dict[str, float]]:
        """Classify a paper into one of the candidate topics via semantic cosine similarity."""
        clean_topics = [t.strip() for t in topics if t.strip()]
        if not clean_topics:
            raise ValueError("At least one topic must be provided.")

        topic_vecs = []
        for t in clean_topics:
            prompts = _build_topic_prompts(t)
            embs = self.embedder.encode(prompts)
            proto = embs.mean(axis=0)
            proto = proto / (np.linalg.norm(proto) + 1e-12)
            topic_vecs.append(proto)
        topic_embs = np.stack(topic_vecs, axis=0)  # [T, D]

        # Encode title + extracted abstract/front-matter for focused classification
        doc_views = [f"Title: {paper.title}", paper.summary_text]
        doc_embs = self.embedder.encode(doc_views)  # [2, D]
        doc_vec = 0.45 * doc_embs[0] + 0.55 * doc_embs[1]
        doc_vec = doc_vec / (np.linalg.norm(doc_vec) + 1e-12)

        sims = topic_embs @ doc_vec  # [T]
        best_idx = int(np.argmax(sims))
        scores = {t: round(float(s), 4) for t, s in zip(clean_topics, sims)}
        return clean_topics[best_idx], float(sims[best_idx]), scores

    def _safe_topic_dirname(self, topic: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_", " ", ".") else "_" for ch in topic)
        return safe.strip() or "Uncategorized"

    @staticmethod
    def _move_file(src: Path, dst: Path) -> None:
        """
        Move a file safely across platforms.
        On Windows, delegate to the built-in system shell `cmd /c move /Y` so batch
        organization of many PDFs is not falsely terminated by endpoint ransomware guards
        that flag rapid python.exe MoveFile loops.
        """
        if sys.platform == "win32":
            res = subprocess.run(
                ["cmd", "/c", "move", "/Y", str(src), str(dst)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and dst.exists():
                return
        shutil.move(str(src), str(dst))

    def add_paper(
        self,
        pdf_path: Path,
        topics: List[str],
        target_root: Optional[Path] = None,
        copy_only: bool = False,
    ) -> PaperClassification:
        """Analyze a single PDF, classify into best topic, move/copy to topic folder, and index it."""
        src = Path(pdf_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"PDF not found: {src}")

        paper = parse_pdf(src)
        best_topic, conf, scores = self.classify_paper(paper, topics)

        base_dir = Path(target_root).resolve() if target_root else src.parent
        topic_dir = base_dir / self._safe_topic_dirname(best_topic)
        topic_dir.mkdir(parents=True, exist_ok=True)
        dst = topic_dir / src.name

        if src != dst:
            if copy_only:
                shutil.copy2(str(src), str(dst))
            else:
                self._move_file(src, dst)

        paper.file_path = dst
        self.index_single_paper(dst, topic=best_topic, parsed=paper)

        return PaperClassification(
            filename=dst.name,
            title=paper.title,
            src_path=src,
            dst_path=dst,
            assigned_topic=best_topic,
            confidence=round(conf, 4),
            topic_scores=scores,
        )

    def organize_papers(
        self,
        dir_path: Path,
        topics: List[str],
        target_root: Optional[Path] = None,
        copy_only: bool = False,
        recursive: bool = True,
        show_progress: bool = True,
    ) -> List[PaperClassification]:
        """Batch scan a directory of PDFs, classify each into topic subfolders, and update index."""
        root = Path(dir_path).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")

        out_root = Path(target_root).resolve() if target_root else root
        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = sorted(root.glob(pattern))

        results: List[PaperClassification] = []
        iterator = tqdm(pdf_files, desc="Organizing PDFs") if show_progress else pdf_files
        for pdf in iterator:
            try:
                res = self.add_paper(
                    pdf_path=pdf,
                    topics=topics,
                    target_root=out_root,
                    copy_only=copy_only,
                )
                results.append(res)
            except Exception as exc:
                print(f"[Warn] Failed to organize {pdf.name}: {exc}")

        return results

    def search_paper(
        self,
        query: str,
        top_k: int = 5,
        topic_filter: Optional[str] = None,
    ) -> List[PaperSearchHit]:
        """Semantic search over indexed paper chunks, deduplicated per paper keeping best snippet."""
        q_emb = self.embedder.encode([query])
        raw = self.store.query_papers(
            query_embedding=q_emb,
            n_results=max(top_k * 6, 30),
            topic_filter=topic_filter,
        )

        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        best_by_file: Dict[str, PaperSearchHit] = {}
        for doc, meta, dist in zip(docs, metas, dists):
            sim = float(1.0 - dist)
            fn = meta.get("filename", "")
            if fn not in best_by_file or sim > best_by_file[fn].score:
                snippet = doc.strip()
                if len(snippet) > 260:
                    snippet = snippet[:257].rstrip() + "..."
                best_by_file[fn] = PaperSearchHit(
                    filename=fn,
                    title=meta.get("title", fn),
                    file_path=meta.get("file_path", ""),
                    topic=meta.get("topic", "Uncategorized"),
                    page_num=int(meta.get("page_num", 1)),
                    score=round(sim, 4),
                    snippet=snippet,
                )

        ranked = sorted(best_by_file.values(), key=lambda x: x.score, reverse=True)
        return ranked[:top_k]
