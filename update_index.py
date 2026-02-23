#!/usr/bin/env python3
"""
update_index.py — Инкрементальное обновление векторного индекса ChromaDB.

Источники данных:
  - knowledge_base/  : основная база знаний
  - docs_incoming/   : папка для входящих новых документов

Алгоритм:
  1. Загружает state из chroma_db/index_state.json (хеши → chunk_ids)
  2. Сканирует источники, находит новые / изменённые / удалённые файлы
  3. Для изменённых / удалённых: удаляет старые чанки из ChromaDB
  4. Для новых / изменённых: чанкирует → эмбеддинги → добавляет в ChromaDB
  5. Файлы из docs_incoming/ копирует в knowledge_base/ после обработки
  6. Обновляет state и пишет структурированный лог

Запуск:
  python update_index.py                 # обычный запуск (incremental)
  python update_index.py --full          # полная пересборка (как build_index.py)
  python update_index.py --dry-run       # показать изменения без применения
  python update_index.py --source-dir /path/to/new/docs   # произвольный источник

Периодический запуск (cron):
  0 6 * * * cd /path/to/project && python update_index.py >> logs/cron.log 2>&1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path


# ── сторонние библиотеки ──────────────────────────────────────────────────────
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from sentence_transformers import SentenceTransformer


# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================

DEFAULTS = {
    "kb_dir":        "knowledge_base",
    "incoming_dir":  "docs_incoming",
    "db_dir":        "chroma_db",
    "collection":    "aethelgard_knowledge_base",
    "embedding_model": "BAAI/bge-m3",
    "chunk_size":    800,
    "chunk_overlap": 120,
    "log_dir":       "logs",
    "state_file":    "chroma_db/index_state.json",
    "log_file":      "logs/update.log",
    "json_log_file": "logs/update_history.json",
}

FILE_EXTENSIONS = {".md", ".txt"}


# ============================================================
# ЛОГИРОВАНИЕ
# ============================================================

def setup_logging(log_dir: str, dry_run: bool = False) -> logging.Logger:
    """Настраивает вывод в stdout и файл."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / "update.log"

    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if not dry_run:
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(level=logging.INFO, format=fmt, datefmt=datefmt,
                        handlers=handlers, force=True)
    return logging.getLogger("update_index")


# ============================================================
# STATE — отслеживаем, что уже проиндексировано
# ============================================================

@dataclass
class FileRecord:
    """Запись об одном проиндексированном файле."""
    path: str           # абсолютный путь
    rel_path: str       # относительный (для лога)
    content_hash: str   # MD5 содержимого
    mtime: float        # время модификации
    chunk_ids: list[str] = field(default_factory=list)


@dataclass
class IndexState:
    """Полное состояние индекса."""
    files: dict[str, FileRecord] = field(default_factory=dict)  # abs_path → record
    last_run: str = ""
    total_chunks: int = 0
    runs: int = 0


def load_state(state_path: str) -> IndexState:
    p = Path(state_path)
    if not p.exists():
        return IndexState()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        files = {
            k: FileRecord(**v)
            for k, v in data.get("files", {}).items()
        }
        return IndexState(
            files=files,
            last_run=data.get("last_run", ""),
            total_chunks=data.get("total_chunks", 0),
            runs=data.get("runs", 0),
        )
    except Exception:
        return IndexState()


def save_state(state: IndexState, state_path: str) -> None:
    Path(state_path).parent.mkdir(parents=True, exist_ok=True)
    data = {
        "files": {k: asdict(v) for k, v in state.files.items()},
        "last_run": state.last_run,
        "total_chunks": state.total_chunks,
        "runs": state.runs,
    }
    Path(state_path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ============================================================
# УТИЛИТЫ
# ============================================================

def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_title(text: str) -> str:
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("# "):
            return s.lstrip("# ").strip()
    return "Без заголовка"


# ============================================================
# EMBEDDING FUNCTION (ChromaDB-compatible)
# ============================================================

class STEmbeddingFunction(chromadb.EmbeddingFunction):
    def __init__(self, model_name: str):
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._model.encode(
            input, normalize_embeddings=True, batch_size=64
        ).tolist()


# ============================================================
# СКАНИРОВАНИЕ ИСТОЧНИКОВ
# ============================================================

def scan_sources(
    dirs: list[str],
    extensions: set[str] = FILE_EXTENSIONS,
) -> dict[str, float]:
    """
    Сканирует директории, возвращает {abs_path: mtime} для всех файлов.
    """
    found: dict[str, float] = {}
    for d in dirs:
        p = Path(d)
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if f.is_file() and f.suffix.lower() in extensions:
                found[str(f.resolve())] = f.stat().st_mtime
    return found


def classify_changes(
    current: dict[str, float],
    state: IndexState,
) -> tuple[list[str], list[str], list[str]]:
    """
    Классифицирует изменения: (новые, изменённые, удалённые) файлы.

    Сравниваем по mtime (быстро), затем по MD5 для изменённых (точно).
    """
    indexed = set(state.files.keys())
    on_disk = set(current.keys())

    new_files = sorted(on_disk - indexed)
    deleted_files = sorted(indexed - on_disk)

    modified_files: list[str] = []
    for path in sorted(on_disk & indexed):
        rec = state.files[path]
        if current[path] != rec.mtime:
            # mtime изменился → проверяем hash
            if file_md5(path) != rec.content_hash:
                modified_files.append(path)
            else:
                # только mtime (напр., touch) — обновляем mtime в state
                state.files[path].mtime = current[path]

    return new_files, modified_files, deleted_files


# ============================================================
# ЧАНКИНГ
# ============================================================

def chunk_file(
    path: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict]:
    """
    Загружает файл, разбивает на чанки.

    Returns:
        Список словарей с ключами: id, text, metadata
    """
    loader = TextLoader(path, encoding="utf-8")
    docs = loader.load()
    if not docs:
        return []

    text = docs[0].page_content
    title = extract_title(text)
    filename = Path(path).name
    content_hash = file_md5(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )
    lc_chunks = splitter.create_documents([text])

    result = []
    for i, lc_chunk in enumerate(lc_chunks):
        prefix = lc_chunk.page_content[:80].encode()
        short_hash = hashlib.md5(prefix).hexdigest()[:8]
        chunk_id = f"{filename}_{i}_{short_hash}"
        result.append({
            "id": chunk_id,
            "text": lc_chunk.page_content,
            "metadata": {
                "filename": filename,
                "title": title,
                "source": path,
                "chunk_index": i,
                "word_count": len(lc_chunk.page_content.split()),
                "content_hash": content_hash,
            },
        })
    return result


# ============================================================
# CHROMADB ОПЕРАЦИИ
# ============================================================

def get_collection(
    db_dir: str,
    collection_name: str,
    embedding_fn: STEmbeddingFunction,
) -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=db_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:construction_ef": 200,
            "hnsw:search_ef": 100,
        },
    )


def delete_chunks(collection: chromadb.Collection, chunk_ids: list[str]) -> int:
    """Удаляет чанки по IDs. Возвращает количество удалённых."""
    if not chunk_ids:
        return 0
    # ChromaDB молча игнорирует несуществующие IDs
    existing = collection.get(ids=chunk_ids)["ids"]
    if existing:
        collection.delete(ids=existing)
    return len(existing)


def add_chunks(
    collection: chromadb.Collection,
    chunks: list[dict],
    batch_size: int = 500,
) -> int:
    """Добавляет чанки в коллекцию. Возвращает количество добавленных."""
    if not chunks:
        return 0
    ids = [c["id"] for c in chunks]
    docs = [c["text"] for c in chunks]
    metas = [c["metadata"] for c in chunks]

    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            documents=docs[i:end],
            metadatas=metas[i:end],
        )
    return len(ids)


# ============================================================
# JSON ЛОГ ИСТОРИИ
# ============================================================

def append_json_log(
    json_log_path: str,
    run_record: dict,
) -> None:
    """Добавляет запись о запуске в JSON-файл истории."""
    p = Path(json_log_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    if p.exists():
        try:
            history = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            history = []

    history.append(run_record)
    # Храним последние 100 запусков
    if len(history) > 100:
        history = history[-100:]

    p.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================
# ОСНОВНОЙ ПАЙПЛАЙН
# ============================================================

def run_update(
    kb_dir: str,
    incoming_dir: str,
    db_dir: str,
    collection_name: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    state_path: str,
    log_dir: str,
    json_log_path: str,
    full_rebuild: bool = False,
    dry_run: bool = False,
) -> dict:
    """
    Основная функция обновления.

    Returns:
        Словарь с результатами запуска (для JSON-лога).
    """
    log = logging.getLogger("update_index")
    t_start = time.time()
    started_at = datetime.now().isoformat(timespec="seconds")

    log.info("=" * 60)
    log.info("ЗАПУСК ОБНОВЛЕНИЯ ИНДЕКСА")
    log.info(f"  Режим:    {'DRY-RUN (без изменений)' if dry_run else 'INCREMENTAL' if not full_rebuild else 'FULL REBUILD'}")
    log.info(f"  Источники: {kb_dir}/, {incoming_dir}/")
    log.info(f"  ChromaDB:  {db_dir}/")
    log.info(f"  Модель:    {embedding_model}")
    log.info("=" * 60)

    # === Шаг 1: Загрузка state ===
    state = IndexState() if full_rebuild else load_state(state_path)
    if full_rebuild:
        log.info("[State] Полная пересборка: state сброшен")
    else:
        log.info(f"[State] Загружен: {len(state.files)} файлов в индексе")

    # === Шаг 2: Сканирование источников ===
    scan_dirs = [kb_dir, incoming_dir]
    current = scan_sources(scan_dirs)
    log.info(f"[Scan] Найдено файлов на диске: {len(current)}")

    if full_rebuild:
        new_files = sorted(current.keys())
        modified_files: list[str] = []
        deleted_files: list[str] = []
    else:
        new_files, modified_files, deleted_files = classify_changes(current, state)

    log.info(f"[Diff] Новых: {len(new_files)} | "
             f"Изменённых: {len(modified_files)} | "
             f"Удалённых: {len(deleted_files)}")

    if not new_files and not modified_files and not deleted_files:
        elapsed = time.time() - t_start
        log.info("[Result] Изменений нет. Индекс актуален.")
        log.info(f"[Result] Завершено за {elapsed:.1f} сек")
        record = {
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "dry_run" if dry_run else "incremental",
            "status": "no_changes",
            "new_files": 0, "modified_files": 0, "deleted_files": 0,
            "chunks_added": 0, "chunks_deleted": 0,
            "total_chunks": state.total_chunks,
            "elapsed_sec": round(elapsed, 1),
            "errors": [],
        }
        if not dry_run:
            append_json_log(json_log_path, record)
        return record

    if dry_run:
        log.info("[Dry-Run] Изменения (без применения):")
        for f in new_files:
            log.info(f"  + {Path(f).name}")
        for f in modified_files:
            log.info(f"  ~ {Path(f).name}")
        for f in deleted_files:
            log.info(f"  - {Path(f).name}")
        return {"status": "dry_run", "new": len(new_files),
                "modified": len(modified_files), "deleted": len(deleted_files)}

    # === Шаг 3: Инициализация ChromaDB и эмбеддингов ===
    log.info(f"[Init] Загрузка модели эмбеддингов: {embedding_model}")
    embedding_fn = STEmbeddingFunction(embedding_model)

    if full_rebuild:
        # Удаляем коллекцию полностью
        client = chromadb.PersistentClient(
            path=db_dir, settings=Settings(anonymized_telemetry=False)
        )
        try:
            client.delete_collection(collection_name)
            log.info(f"[ChromaDB] Коллекция '{collection_name}' удалена (full rebuild)")
        except Exception:
            pass

    collection = get_collection(db_dir, collection_name, embedding_fn)
    log.info(f"[ChromaDB] Коллекция '{collection_name}': "
             f"{collection.count()} чанков до обновления")

    errors: list[str] = []
    total_added = 0
    total_deleted = 0
    processed_files: list[str] = []

    # === Шаг 4: Удаление чанков изменённых и удалённых файлов ===
    files_to_remove = modified_files + deleted_files
    for path in files_to_remove:
        rec = state.files.get(path)
        if rec and rec.chunk_ids:
            n = delete_chunks(collection, rec.chunk_ids)
            total_deleted += n
            log.info(f"  [-] {Path(path).name}: удалено {n} чанков")
        if path in deleted_files:
            state.files.pop(path, None)

    # === Шаг 5: Индексация новых и изменённых файлов ===
    files_to_index = new_files + modified_files
    incoming_abs = str(Path(incoming_dir).resolve())

    for path in files_to_index:
        filename = Path(path).name
        try:
            log.info(f"  [+] Обработка: {filename}")
            chunks = chunk_file(path, chunk_size, chunk_overlap)
            if not chunks:
                log.warning(f"  [!] {filename}: пустой документ, пропущен")
                continue

            n = add_chunks(collection, chunks)
            total_added += n

            # Обновляем state
            state.files[path] = FileRecord(
                path=path,
                rel_path=str(Path(path).relative_to(Path(".").resolve())
                             if path.startswith(str(Path(".").resolve()))
                             else Path(path).name),
                content_hash=file_md5(path),
                mtime=Path(path).stat().st_mtime,
                chunk_ids=[c["id"] for c in chunks],
            )
            processed_files.append(filename)
            log.info(f"     → {n} чанков добавлено")

            # Если файл из docs_incoming/ → копируем в knowledge_base/
            if str(Path(path).resolve()).startswith(incoming_abs):
                dst = Path(kb_dir) / filename
                shutil.copy2(path, dst)
                log.info(f"     → скопирован в {kb_dir}/{filename}")

        except Exception as e:
            err_msg = f"{filename}: {e}"
            errors.append(err_msg)
            log.error(f"  [ERROR] {err_msg}")

    # === Шаг 6: Сохранение state ===
    state.total_chunks = collection.count()
    state.last_run = started_at
    state.runs += 1
    save_state(state, state_path)

    elapsed = time.time() - t_start
    finished_at = datetime.now().isoformat(timespec="seconds")

    log.info("=" * 60)
    log.info("РЕЗУЛЬТАТ:")
    log.info(f"  Обработано файлов:   {len(processed_files)}")
    log.info(f"  Чанков добавлено:    {total_added}")
    log.info(f"  Чанков удалено:      {total_deleted}")
    log.info(f"  Итого в индексе:     {state.total_chunks}")
    log.info(f"  Ошибок:              {len(errors)}")
    log.info(f"  Затрачено:           {elapsed:.1f} сек")
    log.info(f"  Завершено:           {finished_at}")
    if errors:
        for e in errors:
            log.error(f"  [ERROR] {e}")
    log.info("=" * 60)

    # === Шаг 7: JSON-лог ===
    record = {
        "started_at": started_at,
        "finished_at": finished_at,
        "mode": "full_rebuild" if full_rebuild else "incremental",
        "status": "ok" if not errors else "completed_with_errors",
        "source_dirs": [kb_dir, incoming_dir],
        "new_files": len(new_files),
        "modified_files": len(modified_files),
        "deleted_files": len(deleted_files),
        "files_processed": processed_files,
        "chunks_added": total_added,
        "chunks_deleted": total_deleted,
        "total_chunks": state.total_chunks,
        "elapsed_sec": round(elapsed, 1),
        "errors": errors,
    }
    append_json_log(json_log_path, record)

    # === Шаг 8: Краткая строка в стиле "index updated" ===
    status_line = (
        f"index updated at {started_at[:10]}, "
        f"{len(new_files)} files added, "
        f"{len(modified_files)} files modified, "
        f"{len(errors)} errors"
    )
    log.info(status_line)

    return record


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Инкрементальное обновление ChromaDB индекса",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--kb-dir",    default=DEFAULTS["kb_dir"],
                        help="Основная папка базы знаний")
    parser.add_argument("--incoming",  default=DEFAULTS["incoming_dir"],
                        help="Папка входящих документов")
    parser.add_argument("--source-dir", default=None,
                        help="Дополнительная папка источника данных")
    parser.add_argument("--db-dir",    default=DEFAULTS["db_dir"],
                        help="Путь к ChromaDB")
    parser.add_argument("--collection", default=DEFAULTS["collection"],
                        help="Имя коллекции ChromaDB")
    parser.add_argument("--model",     default=DEFAULTS["embedding_model"],
                        help="Модель sentence-transformers")
    parser.add_argument("--chunk-size",    type=int, default=DEFAULTS["chunk_size"])
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULTS["chunk_overlap"])
    parser.add_argument("--state",     default=DEFAULTS["state_file"],
                        help="Путь к файлу состояния")
    parser.add_argument("--log-dir",   default=DEFAULTS["log_dir"])
    parser.add_argument("--full",      action="store_true",
                        help="Полная пересборка индекса (игнорирует state)")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Показать изменения без применения")
    args = parser.parse_args()

    # Переходим в папку проекта (чтобы относительные пути работали)
    script_dir = Path(__file__).parent.resolve()
    os.chdir(script_dir)

    log = setup_logging(args.log_dir, dry_run=args.dry_run)

    incoming = args.incoming
    if args.source_dir:
        # Если передан --source-dir, используем его как папку входящих
        incoming = args.source_dir

    json_log = str(Path(args.log_dir) / "update_history.json")

    run_update(
        kb_dir=args.kb_dir,
        incoming_dir=incoming,
        db_dir=args.db_dir,
        collection_name=args.collection,
        embedding_model=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        state_path=args.state,
        log_dir=args.log_dir,
        json_log_path=json_log,
        full_rebuild=args.full,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()