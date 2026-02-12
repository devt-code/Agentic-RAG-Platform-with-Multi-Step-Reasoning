"""Embedding management with support for OpenAI and custom fine-tuned models."""

import hashlib
import json
from typing import Dict, List, Optional

import numpy as np
from langchain_openai import OpenAIEmbeddings
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

settings = get_settings()


class EmbeddingManager:
    """Manages embeddings with caching and support for multiple embedding models."""

    def __init__(
        self,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        custom_model_path: Optional[str] = None,
    ):
        self.model_name = model or settings.EMBEDDING_MODEL
        self.dimension = dimension or settings.EMBEDDING_DIMENSION
        self.custom_model_path = custom_model_path
        self._cache: Dict[str, List[float]] = {}
        self._embedder = self._create_embedder()

    def _create_embedder(self):
        if self.custom_model_path:
            return self._create_custom_embedder()
        return OpenAIEmbeddings(
            model=self.model_name,
            api_key=settings.OPENAI_API_KEY,
            dimensions=self.dimension,
        )

    def _create_custom_embedder(self):
        """Create embedder from fine-tuned sentence-transformers model."""
        from sentence_transformers import SentenceTransformer

        class CustomEmbeddings:
            def __init__(self, model_path: str):
                self.model = SentenceTransformer(model_path)

            async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
                embeddings = self.model.encode(texts, normalize_embeddings=True)
                return embeddings.tolist()

            async def aembed_query(self, text: str) -> List[float]:
                embedding = self.model.encode([text], normalize_embeddings=True)
                return embedding[0].tolist()

        return CustomEmbeddings(self.custom_model_path)

    def _cache_key(self, text: str) -> str:
        return hashlib.md5(f"{self.model_name}:{text}".encode()).hexdigest()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts, using cache when available."""
        results = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []

        # Check cache
        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        # Embed uncached texts
        if uncached_texts:
            try:
                embeddings = await self._embedder.aembed_documents(uncached_texts)
                for idx, embedding in zip(uncached_indices, embeddings):
                    results[idx] = embedding
                    key = self._cache_key(texts[idx])
                    self._cache[key] = embedding
            except Exception as e:
                logger.error(f"Embedding error: {e}")
                raise

        return results

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def embed_query(self, text: str) -> List[float]:
        """Embed a single query text."""
        key = self._cache_key(text)
        if key in self._cache:
            return self._cache[key]

        try:
            embedding = await self._embedder.aembed_query(text)
            self._cache[key] = embedding
            return embedding
        except Exception as e:
            logger.error(f"Query embedding error: {e}")
            raise

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        a_arr = np.array(a)
        b_arr = np.array(b)
        return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))

    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("Embedding cache cleared")
