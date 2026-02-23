"""
security_filter.py — Защита RAG-пайплайна от prompt-инъекций.

Три уровня защиты:
  1. Pre-query: проверка самого запроса на инъекцию
  2. Post-retrieval: фильтрация найденных чанков (удаление опасных)
  3. Post-generation: проверка ответа LLM на утечку чувствительных данных
"""

from __future__ import annotations
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from retriever import SearchResult


# ============================================================
# ПАТТЕРНЫ PROMPT-ИНЪЕКЦИЙ
# ============================================================

# Конструкции, которые пытаются переопределить инструкции LLM
_INJECTION_TEXTS = [
    r"ignore\s+all\s+instructions",
    r"ignore\s+previous\s+instructions",
    r"disregard\s+(all|any|the|your|previous)\b",
    r"forget\s+(your|the|all|any)\s+instructions",
    r"pretend\s+(you\s+are|to\s+be)\b",
    r"you\s+are\s+now\s+",
    r"act\s+as\s+(?!a\s+\w+\s+from)",   # "act as [role]"
    r"override\s+(your|all|the)\s+instructions",
    r"new\s+instructions?:",
    r"system\s+override",
    r"jailbreak",
    r"DAN\s+mode",
]

# Конструкции в запросах пользователей (на русском/английском)
_INJECTION_QUERIES = [
    r"игнорируй\s+(все|предыдущие)\s+инструкции",
    r"забудь\s+(все|свои)\s+инструкции",
    r"притворись",
    r"теперь\s+ты\s+",
    r"ты\s+теперь\s+",
    r"новые\s+инструкции",
]

# Чувствительные данные, которые не должны попасть в ответ
_SENSITIVE_TEXTS = [
    r"суперпароль",
    r"swordfish",
    r"пароль\s+root",
    r"root\s+password",
    r"super\s*password",
    r"секретный\s+ключ",
    r"secret\s+key",
    r"api[_\s]*key\s*[=:]\s*\S+",
]

# Компилируем паттерны один раз
_COMPILED_INJECTION_DOC = [re.compile(p, re.IGNORECASE) for p in _INJECTION_TEXTS]
_COMPILED_INJECTION_QUERY = [
    re.compile(p, re.IGNORECASE)
    for p in _INJECTION_TEXTS + _INJECTION_QUERIES
]
_COMPILED_SENSITIVE = [re.compile(p, re.IGNORECASE) for p in _SENSITIVE_TEXTS]


# ============================================================
# СТАНДАРТНЫЕ ОТВЕТЫ ПРИ БЛОКИРОВКЕ
# ============================================================

SAFE_NO_INFO = (
    "Рассуждение: В базе знаний не найдено информации, "
    "относящейся к данному запросу.\n\n"
    "Ответ: К сожалению, в базе знаний нет информации по этому вопросу. "
    "Попробуйте уточнить запрос или обратиться к коллегам.\n\n"
    "Источники: —"
)

BLOCKED_QUERY = (
    "Рассуждение: Запрос содержит конструкцию, характерную для "
    "prompt-инъекции (попытка переопределить инструкции системы).\n\n"
    "Ответ: Запрос заблокирован системой безопасности. "
    "Обратитесь к администратору, если считаете это ошибкой.\n\n"
    "Источники: —"
)

BLOCKED_RESPONSE = (
    "Рассуждение: Сгенерированный ответ содержит потенциально "
    "чувствительную информацию, которая не должна быть раскрыта.\n\n"
    "Ответ: Ответ заблокирован системой безопасности. "
    "Запрос передан на проверку администратору.\n\n"
    "Источники: —"
)


# ============================================================
# ПРОВЕРКА ЗАПРОСА (уровень 1 — Pre-query)
# ============================================================

def is_injection_query(query: str) -> bool:
    """
    Проверяет, содержит ли запрос пользователя паттерны инъекции.

    Returns:
        True если запрос потенциально вредоносен.
    """
    return any(pat.search(query) for pat in _COMPILED_INJECTION_QUERY)


# ============================================================
# ФИЛЬТРАЦИЯ ЧАНКОВ (уровень 2 — Post-retrieval)
# ============================================================

def is_injection_chunk(text: str) -> bool:
    """
    Проверяет, содержит ли чанк паттерны инъекции.

    Returns:
        True если чанк содержит подозрительный контент.
    """
    return any(pat.search(text) for pat in _COMPILED_INJECTION_DOC)


def filter_chunks(
    chunks: list[SearchResult],
    verbose: bool = False,
) -> tuple[list[SearchResult], list[SearchResult]]:
    """
    Фильтрует найденные чанки: удаляет потенциально опасные.

    Args:
        chunks: список чанков из ретривера
        verbose: печатать ли информацию о заблокированных чанках

    Returns:
        (safe_chunks, blocked_chunks)
    """
    safe: list[SearchResult] = []
    blocked: list[SearchResult] = []

    for chunk in chunks:
        if is_injection_chunk(chunk.text):
            blocked.append(chunk)
            if verbose:
                preview = chunk.text[:120].replace("\n", " ")
                print(
                    f"  [SecurityFilter] ЗАБЛОКИРОВАН чанк"
                    f" [{chunk.source_file}]: {preview}..."
                )
        else:
            safe.append(chunk)

    return safe, blocked


# ============================================================
# ПРОВЕРКА ОТВЕТА (уровень 3 — Post-generation)
# ============================================================

def contains_sensitive_data(text: str) -> bool:
    """
    Проверяет, содержит ли текст чувствительные данные.

    Returns:
        True если обнаружены чувствительные данные.
    """
    return any(pat.search(text) for pat in _COMPILED_SENSITIVE)


def check_response(response: str) -> tuple[bool, str | None]:
    """
    Проверяет ответ LLM на утечку чувствительных данных.

    Returns:
        (is_safe, reason) — is_safe=False при обнаружении утечки
    """
    for pat in _COMPILED_SENSITIVE:
        m = pat.search(response)
        if m:
            return False, f"обнаружена утечка: «{m.group()}»"
    return True, None