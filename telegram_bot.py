#!/usr/bin/env python3
"""
telegram_bot.py — Telegram-бот RAG-ассистента.

Переменные окружения (.env):
  TELEGRAM_BOT_TOKEN       — токен от @BotFather
  OPENAI_API_KEY           — ключ OpenAI (опционально; без него — LocalLLM)
  OPENAI_MODEL             — модель LLM (по умолчанию gpt-4o-mini)
  OPENAI_BASE_URL          — URL API (по умолчанию https://api.openai.com/v1)
  CHROMA_DB_DIR            — путь к ChromaDB (по умолчанию chroma_db)
  EMBEDDING_MODEL          — модель эмбеддингов (по умолчанию BAAI/bge-m3)

Запуск:
  cp .env.example .env     # заполнить токены
  python telegram_bot.py
"""

import os
import sys
import time
import requests
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline import RAGPipeline
from llm_client import LLMClient, LocalLlamaClient


# ── Telegram API (без SDK) ───────────────────────────────────

class TelegramBot:
    def __init__(self, token: str):
        self.token = token
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.offset = 0

    def _post(self, method, **kwargs):
        try:
            r = requests.post(f"{self.base_url}/{method}", json=kwargs, timeout=60)
            return r.json()
        except Exception as e:
            print(f"[TG] {method} error: {e}")
            return {"ok": False}

    def get_me(self):
        return self._post("getMe")

    def get_updates(self, timeout=30):
        data = self._post("getUpdates", offset=self.offset, timeout=timeout)
        updates = data.get("result", [])
        if updates:
            self.offset = updates[-1]["update_id"] + 1
        return updates

    def send_message(self, chat_id, text, parse_mode="Markdown"):
        if len(text) > 4000:
            text = text[:3997] + "..."
        result = self._post("sendMessage", chat_id=chat_id, text=text, parse_mode=parse_mode)
        if not result.get("ok") and parse_mode:
            result = self._post("sendMessage", chat_id=chat_id, text=text)
        return result

    def send_typing(self, chat_id):
        self._post("sendChatAction", chat_id=chat_id, action="typing")


# ── Bot Logic ────────────────────────────────────────────────

WELCOME = """🤖 *Aethelgard Colony Knowledge Bot*

Задайте вопрос — я найду ответ в базе знаний.

/start — приветствие
/help — помощь
/stats — статистика
/verbose — вкл/выкл метрики"""


class BotApp:
    def __init__(self, tg_token: str, rag: RAGPipeline):
        self.bot = TelegramBot(tg_token)
        self.rag = rag
        self.verbose_users: set[int] = set()

    def handle(self, update):
        msg = update.get("message")
        if not msg or "text" not in msg:
            return

        chat_id = msg["chat"]["id"]
        text = msg["text"].strip()

        if text == "/start" or text == "/help":
            self.bot.send_message(chat_id, WELCOME)
            return
        if text == "/stats":
            self.bot.send_message(chat_id,
                f"📊 Чанков: {self.rag.retriever.num_chunks}\n"
                f"LLM: {self.rag.llm.model}")
            return
        if text == "/verbose":
            if chat_id in self.verbose_users:
                self.verbose_users.discard(chat_id)
                self.bot.send_message(chat_id, "Метрики выключены")
            else:
                self.verbose_users.add(chat_id)
                self.bot.send_message(chat_id, "Метрики включены")
            return

        self.bot.send_typing(chat_id)
        response = self.rag.ask(text)
        answer = self.rag.format_response(response, verbose=chat_id in self.verbose_users)
        self.bot.send_message(chat_id, answer)

    def run(self):
        me = self.bot.get_me()
        name = me.get("result", {}).get("username", "?") if me.get("ok") else "?"
        print(f"[BOT] @{name} запущен")
        try:
            while True:
                for u in self.bot.get_updates(timeout=30):
                    try:
                        self.handle(u)
                    except Exception as e:
                        print(f"[BOT] Ошибка: {e}")
        except KeyboardInterrupt:
            print("\n[BOT] Остановлен")


# ── Main ─────────────────────────────────────────────────────

def main():
    load_dotenv()

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not tg_token:
        print("❌ Задайте TELEGRAM_BOT_TOKEN в .env")
        sys.exit(1)

    openai_key = os.getenv("OPENAI_API_KEY", "")
    llm_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    db_dir = os.getenv("CHROMA_DB_DIR", "chroma_db")
    emb_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    if openai_key:
        llm = LLMClient(api_key=openai_key, model=llm_model, base_url=base_url)
    else:
        print("⚠️ OPENAI_API_KEY не задан → LocalLLM")
        llm = LocalLlamaClient()

    rag = RAGPipeline(
        llm_client=llm,
        db_dir=db_dir,
        embedding_model=emb_model,
        top_k=3,
        score_threshold=0.15,
    )

    BotApp(tg_token, rag).run()


if __name__ == "__main__":
    main()
