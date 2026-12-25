"""Intelligent image management: CLIP indexing and natural-language text-to-image search."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from PIL import Image, ImageOps

from .config import SUPPORTED_IMAGE_EXTS
from .embedders import ClipEmbedder
from .vector_store import MultimodalVectorStore


@dataclass
class ImageSearchHit:
    filename: str
    file_path: str
    score: float
    width: int
    height: int


class ImageManager:
    """Handles CLIP image embedding indexing and cross-modal text-to-image search."""

    def __init__(
        self,
        store: MultimodalVectorStore,
        clip_embedder: ClipEmbedder,
    ) -> None:
        self.store = store
        self.clip_embedder = clip_embedder

    def index_images(
        self, dir_path: Path, recursive: bool = True, batch_size: int = 32
    ) -> Dict[str, int]:
        """Scan a directory of images, compute CLIP embeddings, and store in ChromaDB."""
        root = Path(dir_path).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Image directory not found: {root}")

        candidates = root.rglob("*") if recursive else root.glob("*")
        image_paths = sorted(
            p for p in candidates if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        )

        if not image_paths:
            return {"found": 0, "indexed": 0}

        embeddings = self.clip_embedder.encode_images(image_paths, batch_size=batch_size)
        ids = []
        metadatas = []
        for p in image_paths:
            with Image.open(p) as im:
                w, h = im.size
            ids.append(str(p.relative_to(root)).replace("\\", "/"))
            metadatas.append(
                {
                    "filename": p.name,
                    "file_path": str(p),
                    "width": w,
                    "height": h,
                }
            )

        self.store.upsert_images(ids=ids, embeddings=embeddings, metadatas=metadatas)
        return {"found": len(image_paths), "indexed": len(image_paths)}

    def search_image(
        self,
        query: str,
        top_k: int = 5,
        save_grid: Optional[Path] = None,
    ) -> List[ImageSearchHit]:
        """Search indexed images using a natural language query."""
        q_emb = self.clip_embedder.encode_text_query(query)
        raw = self.store.query_images(query_embedding=q_emb, n_results=top_k)

        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        hits: List[ImageSearchHit] = []
        for meta, dist in zip(metas, dists):
            hits.append(
                ImageSearchHit(
                    filename=meta.get("filename", ""),
                    file_path=meta.get("file_path", ""),
                    score=round(float(1.0 - dist), 4),
                    width=int(meta.get("width", 0)),
                    height=int(meta.get("height", 0)),
                )
            )

        if save_grid and hits:
            self._save_result_grid(query, hits, Path(save_grid))

        return hits

    @staticmethod
    def _save_result_grid(query: str, hits: List[ImageSearchHit], out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = len(hits)
        cols = min(n, 5)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows))
        axes_list = [axes] if n == 1 else list(axes.flat)

        for ax, idx in zip(axes_list, range(len(axes_list))):
            if idx < n:
                hit = hits[idx]
                img = ImageOps.pad(
                    Image.open(hit.file_path).convert("RGB"),
                    (400, 300),
                    color=(245, 245, 245),
                )
                ax.imshow(img)
                ax.set_title(
                    f"Top-{idx + 1}: {hit.filename}\nScore: {hit.score:.4f}",
                    fontsize=9.5,
                    pad=5,
                )
            ax.axis("off")

        plt.suptitle(f'Text-to-Image Query: "{query}"', fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig(out_path, dpi=160)
        plt.close(fig)
