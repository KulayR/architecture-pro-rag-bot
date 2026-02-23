"""
llm_client.py — Клиент для обращения к LLM (OpenAI / Azure OpenAI).

Использует requests напрямую — не требует openai SDK.
Поддерживает: OpenAI API, Azure OpenAI, любой OpenAI-совместимый API.
"""

import json
import requests
from typing import Optional


class LLMClient:
    """
    Универсальный клиент для OpenAI-совместимых API.

    Поддерживает:
      - OpenAI: base_url="https://api.openai.com/v1"
      - Azure OpenAI: base_url="https://{resource}.openai.azure.com/openai/deployments/{deployment}"
      - Локальный vLLM/Ollama: base_url="http://localhost:8000/v1"
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.3,
        max_tokens: int = 1500,
        timeout: int = 60,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, messages: list[dict],
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> str:
        """
        Отправляет запрос к Chat Completions API.

        Args:
            messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
            temperature: переопределение температуры (опционально)
            max_tokens: переопределение max_tokens (опционально)

        Returns:
            Текст ответа модели.

        Raises:
            LLMError: при ошибке API
        """
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }

        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()

            if "choices" in data and len(data["choices"]) > 0:
                return data["choices"][0]["message"]["content"].strip()
            else:
                raise LLMError(f"Некорректный ответ API: {data}")

        except requests.exceptions.Timeout:
            raise LLMError("Таймаут запроса к LLM API")
        except requests.exceptions.ConnectionError:
            raise LLMError("Не удалось подключиться к LLM API. Проверьте base_url и сеть.")
        except requests.exceptions.HTTPError as e:
            error_detail = ""
            try:
                error_detail = response.json().get("error", {}).get("message", "")
            except Exception:
                pass
            raise LLMError(f"HTTP ошибка {response.status_code}: {error_detail or str(e)}")

    def health_check(self) -> bool:
        """Проверяет доступность API."""
        try:
            self.chat(
                [{"role": "user", "content": "Ответь одним словом: работаешь?"}],
                max_tokens=10,
            )
            return True
        except Exception:
            return False


class LLMError(Exception):
    """Ошибка при обращении к LLM."""
    pass


class MockLLMClient:
    """
    Mock-клиент для тестирования без реального API.
    Генерирует ответы на основе контекста из промпта.
    """

    def __init__(self):
        self.model = "mock-llm"

    def chat(self, messages: list[dict], **kwargs) -> str:
        # Извлекаем вопрос и контекст из промпта
        user_msg = messages[-1]["content"] if messages else ""

        # Ищем вопрос (последний "Вопрос:" в промпте — реальный запрос)
        question = ""
        if "Вопрос:" in user_msg:
            parts = user_msg.split("Вопрос:")
            q_part = parts[-1].split("\n")[0].strip()
            question = q_part

        # Ищем контекст (после последнего "Контекст из базы знаний:")
        context = ""
        if "Контекст из базы знаний:" in user_msg:
            # Берём последний блок контекста (реальный, не из few-shot)
            all_ctx = user_msg.split("Контекст из базы знаний:")
            last_ctx = all_ctx[-1]
            ctx_end = last_ctx.index("Ассистент:") if "Ассистент:" in last_ctx else len(last_ctx)
            context = last_ctx[:ctx_end].strip()

        # Проверяем, содержит ли контекст реально релевантную информацию
        # (для Mock LLM — простая эвристика по пересечению ключевых слов)
        query_words = set(question.lower().split())
        irrelevant_keywords = {"docker", "установить", "акций", "бирже", "курс",
                               "kubernetes", "python", "javascript", "api", "sql",
                               "погода", "рецепт", "код", "программ"}
        if query_words & irrelevant_keywords and not any(
            kw in context.lower() for kw in ["docker", "акци", "бирж", "курс"]
            if kw in question.lower()
        ):
            return (
                f"Рассуждение: Пользователь спрашивает: «{question}». "
                "Хотя в контексте есть документы с частичным совпадением слов, "
                "ни один из них не содержит информации по данной теме.\n\n"
                "Ответ: К сожалению, в базе знаний нет информации по этому вопросу. \n\n"
                "Источники: —"
            )

        if "(Релевантные документы не найдены" in context or not context:
            return (
                "Рассуждение: В предоставленном контексте отсутствует информация "
                "по данному вопросу.\n\n"
                "Ответ: К сожалению, в базе знаний нет информации по этому вопросу. "
                "Попробуйте уточнить запрос или обратиться к коллегам.\n\n"
                "Источники: —"
            )

        # Извлекаем источники и чистый текст из каждого чанка
        sources = []
        context_chunks = []
        current_chunk_lines = []
        current_source = ""

        for line in context.split("\n"):
            if line.startswith("[Источник:"):
                # Сохраняем предыдущий чанк
                if current_chunk_lines:
                    context_chunks.append({
                        "source": current_source,
                        "text": "\n".join(current_chunk_lines).strip()
                    })
                    current_chunk_lines = []
                # Парсим источник
                src = line.split("|")[0].replace("[Источник:", "").strip().rstrip("]")
                current_source = src
                if src not in sources:
                    sources.append(src)
            else:
                if line.strip():
                    current_chunk_lines.append(line)

        if current_chunk_lines:
            context_chunks.append({
                "source": current_source,
                "text": "\n".join(current_chunk_lines).strip()
            })

        # Берём первый (наиболее релевантный) чанк
        if context_chunks:
            best_chunk = context_chunks[0]
            summary = best_chunk["text"][:600]
            if len(best_chunk["text"]) > 600:
                last_dot = summary.rfind(".")
                if last_dot > 200:
                    summary = summary[:last_dot + 1]
        else:
            summary = context[:400]

        src_str = ", ".join(f"[{s}]" for s in sources) if sources else "—"

        return (
            f"Рассуждение: Пользователь спрашивает: «{question}». "
            f"В контексте из документов {src_str} содержится релевантная информация.\n\n"
            f"Ответ: {summary}\n\n"
            f"Источники: {src_str}"
        )

    def health_check(self) -> bool:
        return True

class LocalLlamaClient(LLMClient):
    """
    Клиент для работы с локальной Llama 3.1 8B.
    По умолчанию настроен на сервер Ollama (http://localhost:11434/v1).
    Если используете LM Studio, измените base_url на http://localhost:1234/v1.
    """

    def __init__(
        self,
        # Название модели в Ollama обычно "llama3.1" или "llama3.1:8b"
        model: str = "llama3.1",
        # Стандартный адрес OpenAI-совместимого API в Ollama
        base_url: str = "http://localhost:11434/v1",
        # Локальным серверам не нужен реальный ключ, но формат требует любую строку
        api_key: str = "local-key",
        temperature: float = 0.3,
        max_tokens: int = 1500,
        timeout: int = 120, # Для локальных моделей лучше ставить таймаут побольше
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout
        )
