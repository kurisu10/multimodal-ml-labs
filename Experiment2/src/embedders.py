"""Multimodal embedding backends: SentenceTransformers for text and CLIP for images."""

import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

from .config import DEFAULT_CLIP_MODEL, DEFAULT_TEXT_MODEL, ZH_VISUAL_HINTS

CLIP_QUERY_TEMPLATES = [
    "a photo of {}.",
    "a clear photo of {}.",
    "{}",
]


def _has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def expand_visual_query(query: str) -> List[str]:
    """Build CLIP text prompts from a natural language query (supports EN and basic ZH hints)."""
    base_queries = [query.strip()]
    if _has_cjk(query):
        matched_en = [en for zh, en in ZH_VISUAL_HINTS.items() if zh in query]
        if matched_en:
            combined = ", ".join(matched_en)
            base_queries = [combined] + matched_en

    prompts: List[str] = []
    for q in base_queries:
        for tmpl in CLIP_QUERY_TEMPLATES:
            p = tmpl.format(q)
            if p not in prompts:
                prompts.append(p)
    return prompts


class TextEmbedder:
    """Multilingual sentence embedding encoder for semantic paper search & classification."""

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embs.astype(np.float32)


class ClipEmbedder:
    """Pre-trained CLIP encoder for cross-modal text-to-image retrieval."""

    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_MODEL,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._processor: Optional[CLIPProcessor] = None
        self._model: Optional[CLIPModel] = None

    def _load(self) -> None:
        if self._model is None or self._processor is None:
            self._processor = CLIPProcessor.from_pretrained(
                self.model_name, use_fast=False
            )
            self._model = CLIPModel.from_pretrained(
                self.model_name, use_safetensors=True
            ).to(self.device)
            self._model.eval()

    @torch.no_grad()
    def encode_images(
        self, image_paths: List[Path], batch_size: int = 32
    ) -> np.ndarray:
        self._load()
        assert self._processor is not None and self._model is not None
        all_feats = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self._processor(images=imgs, return_tensors="pt").to(self.device)
            with torch.cuda.amp.autocast(enabled=self.device.type == "cuda"):
                feats = self._model.get_image_features(**inputs)
            feats = F.normalize(feats.float(), dim=-1)
            all_feats.append(feats.cpu().numpy())

        if not all_feats:
            return np.zeros((0, 768), dtype=np.float32)
        return np.concatenate(all_feats, axis=0).astype(np.float32)

    @torch.no_grad()
    def encode_text_query(self, query: str) -> np.ndarray:
        self._load()
        assert self._processor is not None and self._model is not None
        prompts = expand_visual_query(query)
        inputs = self._processor(
            text=prompts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        with torch.cuda.amp.autocast(enabled=self.device.type == "cuda"):
            feats = self._model.get_text_features(**inputs)
        feats = F.normalize(feats.float(), dim=-1)
        mean_feat = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
        return mean_feat.cpu().numpy().astype(np.float32)
