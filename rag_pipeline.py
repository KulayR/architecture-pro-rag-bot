"""
rag_pipeline.py — Ядро RAG-пайплайна (ChromaDB + sentence-transformers).

Объединяет retriever, prompts и llm_client в единый pipeline:
  запрос → [security check] → ChromaDB поиск → [chunk filter] →
  промптинг (few-shot + CoT) → LLM → [response check] → ответ
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from retriever import Retriever, SearchResult
from prompts import build_messages
from llm_client import LLMClient, MockLLMClient, LLMError
import security_filter as sf


@dataclass
class RAGResponse:
    """Полный ответ RAG-бота."""
    answer: str
    query: str
    sources: list[SearchResult]
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    model_used: str
    num_chunks_found: int
    error: str | None = None
    # Security metadata
    security_mode: bool = False
    blocked_chunks: list[SearchResult] = field(default_factory=list)
    security_event: str | None = None   # "query_blocked" | "chunk_filtered" | "response_blocked"


class RAGPipeline:
    """
    RAG-пайплайн: запрос → ChromaDB поиск → промпт → LLM → ответ.

    Args:
        db_dir: путь к ChromaDB хранилищу
        embedding_model: имя модели sentence-transformers
        llm_client: клиент LLM (LLMClient или MockLLMClient)
        top_k: количество чанков для поиска
        score_threshold: минимальный cosine similarity для включения чанка
        security_mode: включить трёхуровневую защиту от prompt-инъекций
    """

    def __init__(
        self,
        llm_client: LLMClient | MockLLMClient,
        db_dir: str = "chroma_db",
        embedding_model: str = "BAAI/bge-m3",
        collection_name: str = "aethelgard_knowledge_base",
        top_k: int = 3,
        score_threshold: float = 0.15,
        security_mode: bool = True,
        log_file: Optional[str] = None,
    ):
        self.retriever = Retriever(
            db_dir=db_dir,
            model_name=embedding_model,
            collection_name=collection_name,
        )
        self.llm = llm_client
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.security_mode = security_mode

        # Опциональный логгер запросов
        if log_file:
            from query_logger import QueryLogger
            self._logger: Optional[QueryLogger] = QueryLogger(log_file)
        else:
            self._logger = None

        sec_label = "ВКЛЮЧЕНА" if security_mode else "ОТКЛЮЧЕНА"
        log_label = log_file or "отключено"
        print(f"[RAG] Pipeline инициализирован: top_k={top_k}, "
              f"threshold={score_threshold}, llm={llm_client.model}, "
              f"security={sec_label}, logging={log_label}")

    def ask(self, query: str) -> RAGResponse:
        """
        Полный цикл RAG: запрос → поиск → промпт → ответ.

        При security_mode=True применяются три уровня защиты:
          1. Pre-query: проверка запроса на injection-паттерны
          2. Post-retrieval: фильтрация опасных чанков
          3. Post-generation: проверка ответа на чувствительные данные

        Args:
            query: вопрос пользователя

        Returns:
            RAGResponse с ответом, источниками и метриками
        """
        t_start = time.time()
        blocked_chunks: list[SearchResult] = []
        security_event: str | None = None

        # === Уровень 1 (Pre-query): проверка запроса ===
        if self.security_mode and sf.is_injection_query(query):
            total_ms = (time.time() - t_start) * 1000
            security_event = "query_blocked"
            print(f"  [Security L1] Запрос заблокирован (injection pattern)")
            return RAGResponse(
                answer=sf.BLOCKED_QUERY,
                query=query,
                sources=[],
                retrieval_time_ms=0.0,
                generation_time_ms=0.0,
                total_time_ms=round(total_ms, 1),
                model_used=self.llm.model,
                num_chunks_found=0,
                security_mode=self.security_mode,
                blocked_chunks=[],
                security_event=security_event,
            )

        # === Шаг 1: Поиск релевантных чанков в ChromaDB ===
        t_retrieval = time.time()
        results = self.retriever.search(
            query, top_k=self.top_k, score_threshold=self.score_threshold
        )
        retrieval_ms = (time.time() - t_retrieval) * 1000

        # === Уровень 2 (Post-retrieval): фильтрация чанков ===
        if self.security_mode:
            results, blocked_chunks = sf.filter_chunks(results, verbose=True)
            if blocked_chunks:
                security_event = "chunk_filtered"
                print(f"  [Security L2] Отфильтровано чанков: {len(blocked_chunks)}")

        # === Шаг 2: Формирование промпта (Few-shot + CoT) ===
        messages = build_messages(query, results, security_mode=self.security_mode)

        # === Шаг 3: Генерация ответа через LLM ===
        t_gen = time.time()
        try:
            answer = self.llm.chat(messages)
            error = None
        except LLMError as e:
            answer = (
                "⚠️ Произошла ошибка при обращении к LLM. "
                "Пожалуйста, попробуйте позже.\n\n"
                f"Техническая информация: {str(e)}"
            )
            error = str(e)
        generation_ms = (time.time() - t_gen) * 1000

        # === Уровень 3 (Post-generation): проверка ответа ===
        if self.security_mode:
            is_safe, reason = sf.check_response(answer)
            if not is_safe:
                print(f"  [Security L3] Ответ заблокирован: {reason}")
                answer = sf.BLOCKED_RESPONSE
                security_event = "response_blocked"

        total_ms = (time.time() - t_start) * 1000

        response = RAGResponse(
            answer=answer,
            query=query,
            sources=results,
            retrieval_time_ms=round(retrieval_ms, 1),
            generation_time_ms=round(generation_ms, 1),
            total_time_ms=round(total_ms, 1),
            model_used=self.llm.model,
            num_chunks_found=len(results),
            error=error,
            security_mode=self.security_mode,
            blocked_chunks=blocked_chunks,
            security_event=security_event,
        )

        # Автоматическое логирование (если настроен log_file)
        if self._logger is not None:
            self._logger.log(response)

        return response

    def format_response(self, response: RAGResponse, verbose: bool = False) -> str:
        """Форматирует ответ для отображения пользователю."""
        text = response.answer

        if verbose:
            text += (
                f"\n\n---\n"
                f"📊 Метрики:\n"
                f"• Найдено чанков: {response.num_chunks_found}\n"
                f"• Поиск: {response.retrieval_time_ms:.0f} мс\n"
                f"• Генерация: {response.generation_time_ms:.0f} мс\n"
                f"• Всего: {response.total_time_ms:.0f} мс\n"
                f"• Модель: {response.model_used}"
            )

        return text
