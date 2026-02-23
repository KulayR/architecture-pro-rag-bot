#!/usr/bin/env bash
# cron_setup.sh — Установка/удаление cron-задачи для обновления индекса
#
# Использование:
#   bash cron_setup.sh install    # добавить задачу в crontab
#   bash cron_setup.sh remove     # удалить задачу из crontab
#   bash cron_setup.sh show       # показать текущий crontab
#   bash cron_setup.sh test       # запустить update_index.py прямо сейчас

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$(which python3 2>/dev/null || echo python)"
UPDATE_SCRIPT="$SCRIPT_DIR/update_index.py"
LOG_DIR="$SCRIPT_DIR/logs"
CRON_LOG="$LOG_DIR/cron.log"
CRON_TAG="# aethelgard-rag-update"

# cron-расписание: каждый день в 06:00
CRON_SCHEDULE="0 6 * * *"
CRON_CMD="cd \"$SCRIPT_DIR\" && \"$PYTHON\" \"$UPDATE_SCRIPT\" >> \"$CRON_LOG\" 2>&1"
CRON_LINE="$CRON_SCHEDULE $CRON_CMD $CRON_TAG"

install_cron() {
    echo "[cron_setup] Установка cron-задачи..."
    mkdir -p "$LOG_DIR"

    # Считываем текущий crontab (пустой если нет)
    CURRENT_CRONTAB="$(crontab -l 2>/dev/null || true)"

    # Проверяем, не установлена ли уже задача
    if echo "$CURRENT_CRONTAB" | grep -qF "$CRON_TAG"; then
        echo "[cron_setup] Задача уже установлена:"
        echo "$CURRENT_CRONTAB" | grep "$CRON_TAG"
        return 0
    fi

    # Добавляем новую задачу
    (echo "$CURRENT_CRONTAB"; echo "$CRON_LINE") | crontab -
    echo "[cron_setup] Задача добавлена:"
    echo "  $CRON_LINE"
    echo ""
    echo "[cron_setup] Расписание: каждый день в 06:00"
    echo "[cron_setup] Лог: $CRON_LOG"
}

remove_cron() {
    echo "[cron_setup] Удаление cron-задачи..."
    CURRENT_CRONTAB="$(crontab -l 2>/dev/null || true)"

    if ! echo "$CURRENT_CRONTAB" | grep -qF "$CRON_TAG"; then
        echo "[cron_setup] Задача не найдена в crontab"
        return 0
    fi

    echo "$CURRENT_CRONTAB" | grep -vF "$CRON_TAG" | crontab -
    echo "[cron_setup] Задача удалена"
}

show_cron() {
    echo "[cron_setup] Текущий crontab:"
    crontab -l 2>/dev/null || echo "(пустой)"
}

test_run() {
    echo "[cron_setup] Запуск update_index.py..."
    cd "$SCRIPT_DIR"
    "$PYTHON" "$UPDATE_SCRIPT"
}

case "${1:-}" in
    install) install_cron ;;
    remove)  remove_cron ;;
    show)    show_cron ;;
    test)    test_run ;;
    *)
        echo "Использование: $0 {install|remove|show|test}"
        echo ""
        echo "  install  — добавить задачу в crontab (ежедневно в 06:00)"
        echo "  remove   — удалить задачу из crontab"
        echo "  show     — показать текущий crontab"
        echo "  test     — запустить обновление прямо сейчас"
        exit 1
        ;;
esac
