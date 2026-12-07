"""Pluggable lightweight vector embeddings for AirTrain."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

from airtrain.config import AirTrainSettings

EMBED_DIM = 256


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> np.ndarray: ...


def encode_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def decode_vector(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class HashEmbeddingProvider:
    """Zero-dependency deterministic word + char-ngram feature-hashing embeddings."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def embed_sync(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = text.lower().strip()
        if not cleaned:
            return vec
        words = re.findall(r"[a-z0-9_./-]{2,}", cleaned)
        features: list[tuple[str, float]] = [(f"w:{w}", 1.5) for w in words]
        for i in range(len(words) - 1):
            features.append((f"bg:{words[i]}_{words[i + 1]}", 1.2))
        compact = re.sub(r"\s+", " ", cleaned)
        for i in range(max(0, len(compact) - 2)):
            features.append((f"cg:{compact[i:i + 3]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    async def embed(self, text: str) -> np.ndarray:
        return self.embed_sync(text)


class ApiEmbeddingProvider:
    """Remote embedding provider (Gemini or OpenAI) with local hash fallback."""

    def __init__(self, settings: AirTrainSettings) -> None:
        self.settings = settings
        self.fallback = HashEmbeddingProvider()

    async def embed(self, text: str) -> np.ndarray:
        backend = self.settings.embedding_backend
        try:
            if backend == "gemini" and self.settings.gemini_api_key:
                url = f"{self.settings.gemini_base_url.rstrip('/')}/v1beta/models/text-embedding-004:embedContent"
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        url,
                        params={"key": self.settings.gemini_api_key},
                        json={"content": {"parts": [{"text": text[:4000]}]}},
                    )
                    resp.raise_for_status()
                    vals = resp.json()["embedding"]["values"]
                    arr = np.asarray(vals, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    return arr / norm if norm > 0 else arr
            if backend == "openai" and self.settings.openai_api_key:
                url = f"{self.settings.openai_base_url.rstrip('/')}/v1/embeddings"
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                        json={"model": "text-embedding-3-small", "input": text[:4000]},
                    )
                    resp.raise_for_status()
                    vals = resp.json()["data"][0]["embedding"]
                    arr = np.asarray(vals, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    return arr / norm if norm > 0 else arr
        except Exception:
            pass
        return self.fallback.embed_sync(text)


def get_embedding_provider(settings: AirTrainSettings) -> EmbeddingProvider:
    if settings.embedding_backend in ("gemini", "openai"):
        return ApiEmbeddingProvider(settings)
    if settings.embedding_backend == "fastembed":
        try:
            from fastembed import TextEmbedding  # type: ignore

            class _FastEmbedWrapper:
                def __init__(self) -> None:
                    self._model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

                async def embed(self, text: str) -> np.ndarray:
                    vec = next(self._model.embed([text[:4000]]))
                    arr = np.asarray(vec, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    return arr / norm if norm > 0 else arr

            return _FastEmbedWrapper()
        except Exception:
            return HashEmbeddingProvider()
    return HashEmbeddingProvider()
