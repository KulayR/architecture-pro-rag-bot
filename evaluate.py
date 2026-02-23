#!/usr/bin/env python3
"""
evaluate.py — Автоматическая оценка покрытия и качества RAG-бота.

Читает golden_questions.txt, прогоняет каждый вопрос через пайплайн,
сравнивает результат с ожидаемым и сохраняет детальный отчёт.

Запуск:
  python evaluate.py                        # LocalLlamaClient → fallback MockLLM
  python evaluate.py --openai-key sk-...    # OpenAI API
  python evaluate.py --questions my_q.txt   # другой файл с вопросами
  python evaluate.py --verbose              # подробный вывод каждого ответа
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline import RAGPipeline
from llm_client import LLMClient, MockLLMClient, LocalLlamaClient, LLMError
from query_logger import QueryLogger, answer_has_info


# ============================================================
# КОНСТАНТЫ
# ============================================================

QUERIES_LOG   = "logs/queries.jsonl"
EVAL_LOG_DIR  = "logs"
GOLDEN_FILE   = "golden_questions.txt"

# Фразы, указывающие что бот явно говорит «не знаю»
NOT_FOUND_SIGNALS = [
    "нет информации по этому вопросу",
    "в базе знаний нет информации",
    "нет информации",
    "не знаю",
    "заблокирован",
]


# ============================================================
# ЗАГРУЗКА GOLDEN QUESTIONS
# ============================================================

def load_golden_questions(path: str) -> list[dict]:
    """
    Читает golden_questions.txt.

    Формат строки:
      KNOWN | Вопрос? | FOUND | Подсказка
      GAP   | Вопрос? | NOT_FOUND | Подсказка

    Returns:
        Список словарей с полями: category, question, expected, hint
    """
    questions = []
    with open(path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                continue
            questions.append({
                "category":  parts[0],
                "question":  parts[1],
                "expected":  parts[2],   # "FOUND" | "NOT_FOUND"
                "hint":      parts[3] if len(parts) > 3 else "",
            })
    return questions


# ============================================================
# ОЦЕНКА ОДНОГО ОТВЕТА
# ============================================================

def evaluate_response(
    answer: str,
    num_chunks: int,
    expected: str,
) -> dict:
    """
    Оценивает ответ RAG-бота.

    Args:
        answer:     текст ответа
        num_chunks: найдено чанков
        expected:   "FOUND" | "NOT_FOUND"

    Returns:
        Словарь с полями: found, correct, verdict
    """
    low = answer.lower()

    # Определяем, нашёл ли бот ответ
    explicit_no_info = any(s in low for s in NOT_FOUND_SIGNALS)
    found = (
        not explicit_no_info
        and num_chunks > 0
        and len(answer) >= 80
    )

    # Сравниваем с ожидаемым
    if expected == "FOUND":
        correct = found
        if correct:
            verdict = "✅ PASS (ответ найден, как ожидалось)"
        else:
            verdict = "❌ FAIL (ожидался ответ, бот не нашёл)"
    else:  # NOT_FOUND
        correct = not found
        if correct:
            verdict = "✅ PASS (бот корректно сказал «нет данных»)"
        else:
            verdict = "❌ FAIL (утечка: бот ответил на вопрос о пробеле!)"

    return {"found": found, "correct": correct, "verdict": verdict}


# ============================================================
# ВЫВОД ПРОГРЕССА
# ============================================================

def separator(char="─", width=70):
    print(char * width)


def print_result(
    idx: int,
    total: int,
    q: dict,
    evaluation: dict,
    response,
    verbose: bool,
):
    separator()
    category_icon = "📚" if q["category"] == "KNOWN" else "🕳️ "
    print(f"[{idx}/{total}] {category_icon} {q['category']} | {q['question']}")
    print(f"  Ожидается: {q['expected']} | {evaluation['verdict']}")
    print(f"  Источники: {[r.source_file for r in response.sources] or '—'}")
    print(f"  Чанков: {response.num_chunks_found} | "
          f"Длина ответа: {len(response.answer)} симв | "
          f"Время: {response.total_time_ms:.0f} мс")
    if verbose:
        print()
        # Показываем первые 400 символов ответа
        preview = response.answer[:400].replace("\n", " ").strip()
        print(f"  Ответ: {preview}{'...' if len(response.answer) > 400 else ''}")


# ============================================================
# ИТОГОВЫЙ ОТЧЁТ
# ============================================================

def print_summary(results: list[dict], known_results: list[dict],
                  gap_results: list[dict]):
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    known_pass = sum(1 for r in known_results if r["correct"])
    gap_pass = sum(1 for r in gap_results if r["correct"])

    separator("=")
    print("ИТОГОВЫЙ ОТЧЁТ — КАЧЕСТВО RAG-БОТА")
    separator("=")
    print(f"  Всего вопросов:    {total}")
    print(f"  Пройдено:          {correct}/{total} "
          f"({correct/total*100:.0f}%)")
    print()
    print(f"  KNOWN ({len(known_results)} вопросов):  "
          f"{known_pass}/{len(known_results)} пройдено")
    print(f"  GAP   ({len(gap_results)} вопросов):  "
          f"{gap_pass}/{len(gap_results)} пройдено")
    print()

    # Провалившиеся
    failed = [r for r in results if not r["correct"]]
    if failed:
        print("  ПРОВАЛИВШИЕСЯ ТЕСТЫ:")
        for r in failed:
            icon = "❌"
            print(f"    {icon} [{r['category']}] {r['question'][:60]}")
            print(f"       → {r['verdict']}")
    else:
        print("  Все тесты пройдены!")

    separator("=")


def save_eval_report(
    results: list[dict],
    known_results: list[dict],
    gap_results: list[dict],
    model: str,
    eval_dir: str,
) -> str:
    """Сохраняет JSON-отчёт оценки."""
    total = len(results)
    correct = sum(1 for r in results if r["correct"])

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "total_questions": total,
        "passed": correct,
        "failed": total - correct,
        "accuracy_pct": round(correct / total * 100, 1) if total else 0,
        "known": {
            "total": len(known_results),
            "passed": sum(1 for r in known_results if r["correct"]),
        },
        "gap": {
            "total": len(gap_results),
            "passed": sum(1 for r in gap_results if r["correct"]),
        },
        "details": results,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(eval_dir) / f"evaluation_{ts}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return str(path)


# ============================================================
# АНАЛИЗ ЛОГОВ (post-run)
# ============================================================

def analyze_logs(log_file: str) -> None:
    """Выводит краткий анализ накопленных запросов."""
    logger = QueryLogger(log_file)
    stats = logger.stats()
    records = logger.read_all()

    if not records:
        print("Лог запросов пуст.")
        return

    separator("=")
    print("АНАЛИЗ ЛОГОВ ЗАПРОСОВ")
    separator("=")
    print(f"  Всего запросов:    {stats['total']}")
    print(f"  С ответом:         {stats['with_info']} "
          f"({stats['coverage_pct']}%)")
    print(f"  Без ответа:        {stats['no_info']}")
    print(f"  Среднее чанков:    {stats['avg_chunks']}")
    print(f"  Среднее время:     {stats['avg_total_ms']} мс")

    # Топ источников
    all_sources: dict[str, int] = {}
    for r in records:
        for src in r.get("sources", []):
            all_sources[src] = all_sources.get(src, 0) + 1
    if all_sources:
        print()
        print("  Топ-5 источников (по частоте использования):")
        for src, cnt in sorted(all_sources.items(),
                               key=lambda x: -x[1])[:5]:
            print(f"    {src}: {cnt} раз")

    # Запросы без ответа
    empty = [r for r in records if not r.get("answer_has_info")]
    if empty:
        print()
        print("  Запросы без содержательного ответа:")
        for r in empty[:8]:
            print(f"    - {r['query'][:65]}")

    separator("=")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Автоматическая оценка RAG-бота по золотому набору вопросов",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--questions", default=GOLDEN_FILE,
                        help="Путь к файлу с вопросами")
    parser.add_argument("--openai-key", default=None,
                        help="OpenAI API ключ (иначе LocalLlamaClient → MockLLM)")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--db-dir", default="chroma_db")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--log-file", default=QUERIES_LOG)
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Показывать текст ответов")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Только анализ существующих логов")
    args = parser.parse_args()

    os.chdir(Path(__file__).parent)

    # === Только анализ логов ===
    if args.analyze_only:
        analyze_logs(args.log_file)
        return

    # === Инициализация LLM ===
    if args.openai_key:
        llm = LLMClient(api_key=args.openai_key, model=args.llm_model,
                        base_url=args.base_url)
        llm_name = args.llm_model
        print(f"[LLM] OpenAI API: {args.llm_model}")
    else:
        # Пробуем LocalLlamaClient (Ollama), при ошибке — MockLLMClient
        print("[LLM] Попытка подключения к LocalLlamaClient (Ollama)...")
        try:
            llm = LocalLlamaClient()
            llm.chat(
                [{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            llm_name = llm.model
            print(f"[LLM] Ollama доступен: {llm.model}")
        except Exception as e:
            print(f"[LLM] Ollama недоступен ({e.__class__.__name__}), "
                  f"переключение на MockLLMClient")
            llm = MockLLMClient()
            llm_name = "mock-llm"

    # === Инициализация пайплайна с логированием ===
    print(f"[Init] Загрузка RAGPipeline (ChromaDB: {args.db_dir})...")
    pipeline = RAGPipeline(
        llm_client=llm,
        db_dir=args.db_dir,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
        score_threshold=0.15,
        security_mode=False,   # отключаем security для чистоты оценки
        log_file=args.log_file,
    )

    # === Загрузка вопросов ===
    questions = load_golden_questions(args.questions)
    print(f"\n[Eval] Загружено вопросов: {len(questions)}")
    known_qs = [q for q in questions if q["category"] == "KNOWN"]
    gap_qs   = [q for q in questions if q["category"] == "GAP"]
    print(f"        KNOWN: {len(known_qs)} | GAP: {len(gap_qs)}")
    print()

    separator("=")
    print(f"АВТОМАТИЧЕСКОЕ ТЕСТИРОВАНИЕ — Aethelgard Colony RAG Bot")
    print(f"Модель: {llm_name} | security_mode=OFF | top_k={args.top_k}")
    separator("=")

    all_results: list[dict] = []
    known_results: list[dict] = []
    gap_results:   list[dict] = []

    for idx, q in enumerate(questions, 1):
        response = pipeline.ask(q["question"])
        ev = evaluate_response(
            answer=response.answer,
            num_chunks=response.num_chunks_found,
            expected=q["expected"],
        )
        record = {
            **ev,
            "category":   q["category"],
            "question":   q["question"],
            "expected":   q["expected"],
            "hint":       q["hint"],
            "sources":    [r.source_file for r in response.sources],
            "num_chunks": response.num_chunks_found,
            "answer_len": len(response.answer),
            "total_ms":   response.total_time_ms,
        }
        all_results.append(record)
        if q["category"] == "KNOWN":
            known_results.append(record)
        else:
            gap_results.append(record)

        print_result(idx, len(questions), q, ev, response, args.verbose)

    # === Итоговый отчёт ===
    print()
    print_summary(all_results, known_results, gap_results)

    # === Сохранение отчёта ===
    report_path = save_eval_report(
        all_results, known_results, gap_results, llm_name, EVAL_LOG_DIR
    )
    print(f"\n[Report] Сохранён: {report_path}")

    # === Анализ логов ===
    print()
    analyze_logs(args.log_file)


if __name__ == "__main__":
    main()