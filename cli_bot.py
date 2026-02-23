#!/usr/bin/env python3
"""
cli_bot.py — Консольный интерфейс RAG-бота.

Запуск:
  python cli_bot.py                          # Local LLM
  python cli_bot.py --openai-key sk-...      # OpenAI API
  python cli_bot.py --demo                   # демо-запросы
  python cli_bot.py --model BAAI/bge-m3      # выбор модели эмбеддингов
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline import RAGPipeline
from llm_client import LLMClient, LocalLlamaClient


def run_demo(rag: RAGPipeline):
    """Прогоняет демо-запросы."""
    queries = [
        "Где живет Зара?",
        "Где живет Рокси?",
        "Что любит делать Лира?",
        "Кто такая Мия?",
        "Чем занимается Векс?",
        # Ожидаемые «не знаю»
        "Какой курс акций Этельгард на бирже?",
        "Как установить Docker в Аванпост?",
    ]

    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ RAG-БОТА")
    print("=" * 70)

    for i, query in enumerate(queries, 1):
        print(f"\n{'='*70}")
        print(f"ЗАПРОС {i}: {query}")
        print("=" * 70)

        response = rag.ask(query)
        print(rag.format_response(response, verbose=True))


def run_interactive(rag: RAGPipeline):
    """Интерактивный REPL."""
    print("\n🤖 Этельгард Knowledge Bot (ChromaDB)")
    print("Введите вопрос или 'exit' для выхода.\n")

    while True:
        try:
            query = input("📝 Ваш вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 До свидания!")
            break

        if not query or query.lower() in ("exit", "quit", "q"):
            print("👋 До свидания!")
            break

        response = rag.ask(query)
        print(f"\n{rag.format_response(response, verbose=True)}\n")


def main():
    parser = argparse.ArgumentParser(description="CLI RAG-бота (ChromaDB)")
    parser.add_argument("--db-dir", default="chroma_db", help="Путь к ChromaDB")
    parser.add_argument("--model", default="BAAI/bge-m3",
                        help="Модель эмбеддингов")
    parser.add_argument("--openai-key", default=None, help="OpenAI API ключ")
    parser.add_argument("--llm-model", default="gpt-4o-mini", help="Модель LLM")
    parser.add_argument("--base-url", default="https://api.openai.com/v1", help="URL API")
    parser.add_argument("--demo", action="store_true", help="Прогнать демо-запросы")
    parser.add_argument("--top-k", type=int, default=3, help="Количество чанков")
    args = parser.parse_args()

    # LLM
    if args.openai_key:
        llm = LLMClient(api_key=args.openai_key, model=args.llm_model, base_url=args.base_url)
    else:
        print("[LLM] Local-режим. Для OpenAI: --openai-key sk-...")
        llm = LocalLlamaClient()

    # RAG Pipeline
    rag = RAGPipeline(
        llm_client=llm,
        db_dir=args.db_dir,
        embedding_model=args.model,
        top_k=args.top_k,
        score_threshold=0.15,
    )

    if args.demo:
        run_demo(rag)
    else:
        run_interactive(rag)


if __name__ == "__main__":
    main()
