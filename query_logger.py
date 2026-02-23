"""
query_logger.py — Логирование запросов к RAG-боту.

Сохраняет каждый запрос в JSONL-файл с полями:
  - timestamp        : ISO-8601 время запроса
  - query            : текст вопроса
  - chunks_found     : bool — были ли найдены чанки
  - num_chunks       : int — количество найденных чанков
  - answer_length    : int — длина ответа в символах
  - answer_has_info  : bool — содержит ли ответ содержательную информацию
  - sources          : list[str] — имена файлов-источников
  - retrieval_ms     : float — время поиска в мс
  - total_ms         : float — полное время запроса в мс
  - model            : str — имя LLM
  - security_event   : str | None — "query_blocked" / "chunk_filtered" / "response_blocked"
  - error            : str | None — ошибка, если была

Использование:
  logger = QueryLogger("logs/queries.jsonl")
  response = pipeline.ask("Где живёт Зара?")
  logger.log(response)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_pipeline import RAGResponse


# Фразы, сигнализирующие об отсутствии информации
_NO_INFO_PHRASES = [
    "нет информации по этому вопросу",
    "в базе знаний нет информации",
    "не знаю",
    "нет ответа",
    "заблокирован системой безопасности",
    "релевантные документы не найдены",
]

# Минимальная длина ответа, чтобы считать его содержательным
_MIN_ANSWER_LENGTH = 80


def answer_has_info(answer: str) -> bool:
    """
    Эвристика: возвращает True, если ответ содержит
    содержательную информацию (не «нет данных»).
    """
    if len(answer) < _MIN_ANSWER_LENGTH:
        return False
    low = answer.lower()
    if any(phrase in low for phrase in _NO_INFO_PHRASES):
        return False
    return True


class QueryLogger:
    """
    Логирует запросы к RAG-боту в JSONL-файл.

    Каждый вызов log() добавляет одну JSON-строку в файл.
    Файл создаётся автоматически при первом вызове.
    """

    def __init__(self, log_file: str = "logs/queries.jsonl"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        response: "RAGResponse",
        *,
        session_id: str | None = None,
        extra: dict | None = None,
    ) -> dict:
        """
        Записывает запрос в JSONL-лог.

        Args:
            response:   RAGResponse из RAGPipeline.ask()
            session_id: необязательный идентификатор сессии
            extra:      дополнительные поля (напр. {"expected": "FOUND"})

        Returns:
            Записанный словарь (для дальнейшей обработки).
        """
        record: dict = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "query": response.query,
            "chunks_found": response.num_chunks_found > 0,
            "num_chunks": response.num_chunks_found,
            "answer_length": len(response.answer),
            "answer_has_info": answer_has_info(response.answer),
            "sources": [r.source_file for r in response.sources],
            "retrieval_ms": response.retrieval_time_ms,
            "generation_ms": response.generation_time_ms,
            "total_ms": response.total_time_ms,
            "model": response.model_used,
            "security_event": response.security_event,
            "error": response.error,
        }
        if session_id:
            record["session_id"] = session_id
        if extra:
            record.update(extra)

        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return record

    def read_all(self) -> list[dict]:
        """Читает все записи из JSONL-файла."""
        if not self.log_file.exists():
            return []
        records = []
        with self.log_file.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return records

    def stats(self) -> dict:
        """Быстрая статистика по накопленным логам."""
        records = self.read_all()
        if not records:
            return {"total": 0}

        total = len(records)
        with_info = sum(1 for r in records if r.get("answer_has_info"))
        no_info = total - with_info
        avg_chunks = sum(r.get("num_chunks", 0) for r in records) / total
        avg_time = sum(r.get("total_ms", 0) for r in records) / total

        # Наиболее частые «пустые» запросы (топ-5)
        empty_queries = [r["query"] for r in records if not r.get("answer_has_info")]

        return {
            "total": total,
            "with_info": with_info,
            "no_info": no_info,
            "coverage_pct": round(with_info / total * 100, 1),
            "avg_chunks": round(avg_chunks, 2),
            "avg_total_ms": round(avg_time, 1),
            "empty_queries_sample": empty_queries[:5],
        }