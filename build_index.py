#!/usr/bin/env python3
"""
build_index.py — Создание векторного индекса базы знаний.

Установка зависимостей:
  pip install langchain langchain-community langchain-text-splitters \
              chromadb sentence-transformers

Использование:
  python build_index.py                                    # дефолт: MiniLM + ChromaDB
  python build_index.py --model BAAI/bge-m3                # указание модели
  python build_index.py --query "Кто такой Векс?"          # тестовый запрос
  python build_index.py --kb-dir knowledge_base --db-dir chroma_db
"""

import argparse
import hashlib
import json
import os
import time

# ── LangChain ────────────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# ── ChromaDB ─────────────────────────────────────────────────
import chromadb
from chromadb.config import Settings

# ── Sentence-Transformers ────────────────────────────────────
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. ЗАГРУЗКА ДОКУМЕНТОВ  (LangChain DirectoryLoader)
# ============================================================

def load_documents(kb_dir: str) -> list:
    """
    Загружает .md и .txt файлы из папки через LangChain DirectoryLoader.

    Returns:
        Список LangChain Document объектов с page_content и metadata.
    """
    loader = DirectoryLoader(
        kb_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()

    # Загружаем .txt если есть
    try:
        txt_loader = DirectoryLoader(
            kb_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        docs.extend(txt_loader.load())
    except Exception:
        pass  # нет .txt файлов — ok

    # Добавляем удобные метаданные
    for doc in docs:
        filename = os.path.basename(doc.metadata.get("source", ""))
        doc.metadata["filename"] = filename
        doc.metadata["title"] = _extract_title(doc.page_content)

    print(f"[Loader] Загружено документов: {len(docs)}")
    return docs


def _extract_title(text: str) -> str:
    """Извлекает заголовок из Markdown (первая строка #)."""
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped.lstrip("# ").strip()
    return "Без заголовка"


# ============================================================
# 2. ЧАНКИНГ  (LangChain RecursiveCharacterTextSplitter)
# ============================================================

def split_documents(
    docs: list,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list:
    """
    Разбивает документы на чанки с помощью RecursiveCharacterTextSplitter.

    Разделители расположены от крупных к мелким:
    - Markdown заголовки (##, ###)
    - Двойной перенос строки (параграфы)
    - Одинарный перенос строки
    - Точка + пробел (предложения)
    - Пробел (слова)

    Returns:
        Список LangChain Document объектов (чанков) с метаданными.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n## ",     # Markdown H2
            "\n### ",    # Markdown H3
            "\n\n",      # Параграф
            "\n",        # Строка
            ". ",        # Предложение
            " ",         # Слово
            "",          # Символ (fallback)
        ],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(docs)

    # Добавляем chunk_id в метаданные
    for i, chunk in enumerate(chunks):
        text_hash = hashlib.md5(chunk.page_content[:100].encode()).hexdigest()[:8]
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('filename', 'unk')}_{i}_{text_hash}"
        chunk.metadata["chunk_index"] = i
        chunk.metadata["word_count"] = len(chunk.page_content.split())

    print(f"[Splitter] Чанков создано: {len(chunks)}")
    print(f"[Splitter] Средний размер: {sum(len(c.page_content) for c in chunks) // len(chunks)} символов")
    print(f"[Splitter] Среднее кол-во слов: "
          f"{sum(c.metadata['word_count'] for c in chunks) // len(chunks)}")

    return chunks


# ============================================================
# 3. ЭМБЕДДИНГИ  (sentence-transformers)
# ============================================================

class STEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    ChromaDB-совместимая обёртка над sentence-transformers.

    ChromaDB принимает кастомные embedding functions, реализующие
    метод __call__(input: Documents) -> Embeddings.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        print(f"[Embedder] Загрузка модели: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Размерность: {self.dim}")

    def __call__(self, input: list[str]) -> list[list[float]]:
        """Генерирует эмбеддинги для списка текстов."""
        embeddings = self.model.encode(
            input,
            normalize_embeddings=True,   # L2-нормализация для cosine similarity
            show_progress_bar=len(input) > 50,
            batch_size=64,
        )
        return embeddings.tolist()


# ============================================================
# 4. ИНДЕКСАЦИЯ В CHROMADB
# ============================================================

def create_chroma_index(
    chunks: list,
    embedding_fn: STEmbeddingFunction,
    db_dir: str = "chroma_db",
    collection_name: str = "aethelgard_knowledge_base",
) -> chromadb.Collection:
    """
    Создаёт или обновляет ChromaDB коллекцию с чанками.

    ChromaDB хранит:
      - ids: уникальные идентификаторы чанков
      - documents: тексты чанков
      - metadatas: метаданные (filename, title, chunk_index, word_count)
      - embeddings: векторные представления (генерируются через embedding_fn)

    Используется HNSW-индекс с cosine similarity (по умолчанию в ChromaDB).
    """
    # Инициализация клиента с персистентным хранилищем
    client = chromadb.PersistentClient(
        path=db_dir,
        settings=Settings(anonymized_telemetry=False),
    )

    # Удаляем коллекцию если существует (для чистой пересборки)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    # Создаём коллекцию с нашей embedding function
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine",        # cosine similarity
            "hnsw:construction_ef": 200,    # качество построения индекса
            "hnsw:search_ef": 100,          # качество поиска
        },
    )

    # Подготавливаем данные
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(chunk.metadata["chunk_id"])
        documents.append(chunk.page_content)
        metadatas.append({
            "filename": chunk.metadata.get("filename", ""),
            "title": chunk.metadata.get("title", ""),
            "source": chunk.metadata.get("source", ""),
            "chunk_index": chunk.metadata.get("chunk_index", 0),
            "word_count": chunk.metadata.get("word_count", 0),
        })

    # Загружаем в ChromaDB (эмбеддинги генерируются автоматически)
    print(f"[ChromaDB] Индексация {len(ids)} чанков...")

    # ChromaDB имеет лимит ~5000 на батч, разбиваем при необходимости
    batch_size = 500
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end],
        )

    print(f"[ChromaDB] Коллекция '{collection_name}': {collection.count()} записей")
    print(f"[ChromaDB] Путь: {db_dir}/")

    return collection


# ============================================================
# 5. ПОИСК ПО ИНДЕКСУ
# ============================================================

def search_index(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Выполняет поиск по ChromaDB коллекции.

    ChromaDB автоматически:
      1. Генерирует эмбеддинг запроса через embedding_function коллекции
      2. Ищет ближайших соседей через HNSW-индекс
      3. Возвращает документы с метаданными и расстояниями

    Args:
        collection: ChromaDB коллекция
        query: текстовый запрос
        top_k: количество результатов

    Returns:
        Список результатов с текстом, метаданными и score
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    formatted = []
    for i in range(len(results["ids"][0])):
        # ChromaDB возвращает distances (cosine distance), конвертируем в similarity
        distance = results["distances"][0][i]
        similarity = 1 - distance  # cosine_similarity = 1 - cosine_distance

        formatted.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": round(distance, 4),
            "score": round(similarity, 4),
        })

    return formatted


# ============================================================
# 6. СОХРАНЕНИЕ МЕТАДАННЫХ
# ============================================================

def save_index_metadata(
    db_dir: str,
    num_docs: int,
    num_chunks: int,
    embedding_model: str,
    embedding_dim: int,
    chunk_size: int,
    chunk_overlap: int,
    build_time: float,
):
    """Сохраняет метаданные индекса для документации."""
    metadata = {
        "vector_db": "ChromaDB (PersistentClient, HNSW, cosine)",
        "embedding_model": embedding_model,
        "embedding_model_url": f"https://huggingface.co/{embedding_model}",
        "embedding_dim": embedding_dim,
        "text_splitter": "LangChain RecursiveCharacterTextSplitter",
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "num_documents": num_docs,
        "num_chunks": num_chunks,
        "build_time_sec": round(build_time, 3),
        "knowledge_base": "Aethelgard Colony (переименованный Stardew Valley)",
    }

    path = os.path.join(db_dir, "index_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"[Meta] Метаданные сохранены: {path}")
    return metadata


# ============================================================
# 7. ПОЛНЫЙ ПАЙПЛАЙН
# ============================================================

def build_index(
    kb_dir: str = "knowledge_base",
    db_dir: str = "chroma_db",
    model_name: str = "BAAI/bge-m3",
    collection_name: str = "aethelgard_knowledge_base",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> chromadb.Collection:
    """Полный пайплайн: загрузка → чанкинг → эмбеддинги → ChromaDB."""

    print("=" * 60)
    print("ПОСТРОЕНИЕ ВЕКТОРНОГО ИНДЕКСА (LangChain + ChromaDB)")
    print("=" * 60)
    t_start = time.time()

    # Шаг 1: Загрузка документов
    print(f"\n[1/4] Загрузка документов из {kb_dir}/...")
    docs = load_documents(kb_dir)

    # Шаг 2: Чанкинг
    print(f"\n[2/4] Чанкинг (size={chunk_size}, overlap={chunk_overlap})...")
    chunks = split_documents(docs, chunk_size, chunk_overlap)

    # Шаг 3: Инициализация модели эмбеддингов
    print(f"\n[3/4] Инициализация эмбеддингов...")
    embedding_fn = STEmbeddingFunction(model_name)

    # Шаг 4: Индексация в ChromaDB
    print(f"\n[4/4] Индексация в ChromaDB...")
    collection = create_chroma_index(
        chunks, embedding_fn, db_dir, collection_name
    )

    build_time = time.time() - t_start

    # Сохраняем метаданные
    num_docs = len(set(c.metadata.get("filename", "") for c in chunks))
    meta = save_index_metadata(
        db_dir, num_docs, len(chunks),
        model_name, embedding_fn.dim,
        chunk_size, chunk_overlap, build_time,
    )

    print(f"\n{'='*60}")
    print(f"ИНДЕКС СОЗДАН УСПЕШНО")
    print(f"  Документов: {num_docs}")
    print(f"  Чанков: {len(chunks)}")
    print(f"  Модель: {model_name} (dim={embedding_fn.dim})")
    print(f"  ChromaDB: {db_dir}/")
    print(f"  Время: {build_time:.2f} сек")
    print(f"{'='*60}")

    return collection


# ============================================================
# 8. ДЕМО-ПОИСК
# ============================================================

def demo_search(db_dir: str, model_name: str, queries: list[str], top_k: int = 3):
    """Загружает индекс и выполняет поиск по запросам."""

    print(f"\n{'='*60}")
    print("ДЕМОНСТРАЦИЯ ПОИСКА")
    print(f"{'='*60}")

    # Загружаем ChromaDB и embedding function
    embedding_fn = STEmbeddingFunction(model_name)
    client = chromadb.PersistentClient(
        path=db_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(
        name="aethelgard_knowledge_base",
        embedding_function=embedding_fn,
    )

    print(f"[ChromaDB] Коллекция загружена: {collection.count()} записей\n")

    for query in queries:
        print(f"{'─'*60}")
        print(f"Запрос: \"{query}\"")
        print(f"{'─'*60}")

        t0 = time.time()
        results = search_index(collection, query, top_k)
        t_ms = (time.time() - t0) * 1000

        for i, r in enumerate(results):
            print(f"\n  Результат {i+1} (score: {r['score']:.4f}, distance: {r['distance']:.4f})")
            print(f"  Источник: {r['metadata']['filename']} | {r['metadata']['title']}")
            print(f"  Слов: {r['metadata']['word_count']}")
            preview = r["text"][:250].replace("\n", " ")
            print(f"  Текст: {preview}...")

        print(f"\n  ⏱ Время поиска: {t_ms:.1f} мс\n")


# ============================================================
# 9. CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Построение векторного индекса (LangChain + ChromaDB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--kb-dir", default="knowledge_base",
                        help="Папка с документами базы знаний")
    parser.add_argument("--db-dir", default="chroma_db",
                        help="Путь для ChromaDB хранилища")
    parser.add_argument("--model", default="BAAI/bge-m3",
                        help="Модель sentence-transformers для эмбеддингов")
    parser.add_argument("--chunk-size", type=int, default=800,
                        help="Размер чанка (символы)")
    parser.add_argument("--chunk-overlap", type=int, default=120,
                        help="Перекрытие чанков (символы)")
    parser.add_argument("--query", type=str, default=None,
                        help="Тестовый запрос для поиска")
    parser.add_argument("--search-only", action="store_true",
                        help="Только поиск (индекс уже создан)")
    args = parser.parse_args()

    # Запросы для демо
    queries = [
        "Где живет Зара?",
        "Где живет Рокси?",
        "Что любит делать Лира?",
        "Кто такая Мия?",
        "Чем занимается Векс?",
    ]
    if args.query:
        queries = [args.query]

    if not args.search_only:
        # Строим индекс
        collection = build_index(
            kb_dir=args.kb_dir,
            db_dir=args.db_dir,
            model_name=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

    # Демонстрация поиска
    demo_search(args.db_dir, args.model, queries)


if __name__ == "__main__":
    main()
