"""
retriever.py — Модуль поиска по векторному индексу.

Загружает ChromaDB коллекцию, выполняет семантический поиск по запросу.
"""

import os
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


# ============================================================
# ChromaDB-совместимая Embedding Function
# ============================================================

class STEmbeddingFunction(chromadb.EmbeddingFunction):
    """Обёртка sentence-transformers для ChromaDB."""

    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()

    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            input,
            normalize_embeddings=True,
            batch_size=64,
        )
        return embeddings.tolist()


# ============================================================
# Результат поиска
# ============================================================

@dataclass
class SearchResult:
    """Результат поиска — один чанк с метаданными и score."""
    chunk_id: str
    text: str
    source_file: str
    title: str
    chunk_index: int
    word_count: int
    score: float          # cosine similarity (1 - distance)

    def format_context(self) -> str:
        """Форматирует чанк для вставки в промпт LLM."""
        return (
            f"[Источник: {self.source_file} | Раздел: {self.title} | "
            f"Релевантность: {self.score:.2f}]\n{self.text}"
        )


# ============================================================
# Retriever
# ============================================================

class Retriever:
    """
    Загружает ChromaDB коллекцию и выполняет семантический поиск.

    Args:
        db_dir: путь к папке ChromaDB (например "chroma_db")
        model_name: имя модели sentence-transformers
        collection_name: имя коллекции в ChromaDB
    """

    def __init__(
        self,
        db_dir: str = "chroma_db",
        model_name: str = "BAAI/bge-m3",
        collection_name: str = "aethelgard_knowledge_base",
    ):
        self.db_dir = db_dir
        self.model_name = model_name

        # Инициализация embedding function
        self._embedding_fn = STEmbeddingFunction(model_name)

        # Подключение к ChromaDB
        self._client = chromadb.PersistentClient(
            path=db_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
        )

        print(f"[Retriever] ChromaDB загружен: {self._collection.count()} чанков, "
              f"модель {model_name} (dim={self._embedding_fn.dim})")

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.1,
    ) -> list[SearchResult]:
        """
        Семантический поиск по запросу.

        ChromaDB автоматически:
          1. Генерирует эмбеддинг запроса через embedding_function
          2. Ищет ближайших соседей через HNSW-индекс
          3. Возвращает документы с метаданными и distances

        Args:
            query: текстовый запрос
            top_k: количество результатов
            score_threshold: минимальный cosine similarity (0..1)

        Returns:
            Список SearchResult, отсортированных по убыванию score
        """
        raw = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        results = []
        for i in range(len(raw["ids"][0])):
            # ChromaDB cosine distance → similarity
            distance = raw["distances"][0][i]
            score = 1.0 - distance

            if score < score_threshold:
                continue

            meta = raw["metadatas"][0][i]
            results.append(SearchResult(
                chunk_id=raw["ids"][0][i],
                text=raw["documents"][0][i],
                source_file=meta.get("filename", ""),
                title=meta.get("title", ""),
                chunk_index=meta.get("chunk_index", 0),
                word_count=meta.get("word_count", 0),
                score=round(score, 4),
            ))

        return results

    @property
    def num_chunks(self) -> int:
        """Количество чанков в индексе."""
        return self._collection.count()
