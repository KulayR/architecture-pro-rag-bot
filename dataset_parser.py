import os
import json
import requests
import re
import mwparserfromhell

# 1. Создаем директорию для базы знаний
output_dir = "knowledge_base"
os.makedirs(output_dir, exist_ok=True)

# 2. Сохраняем словарь замен (terms_map.json)
with open("terms_map.json", "r", encoding="utf-8") as f:
    terms_map = json.load(f)

# 3. Список 30+ страниц для скачивания
pages_to_fetch = [
    "Абигейл", "Алекс", "Кэролайн", "Клинт", "Деметриус", "Эллиотт", "Эмили", "Эвелин",
    "Джордж", "Гас", "Хэйли", "Харви", "Джас", "Джоди", "Кент", "Кробус", "Лея",
    "Льюис", "Линус", "Марни", "Мару", "Пэм", "Пенни", "Пьер", "Робин", "Сэм",
    "Сэнди", "Себастиан", "Шейн", "Винсент", "Вилли", "Волшебник"
]

# Сортируем ключи по длине (по убыванию), чтобы "ДжоджаМарт" заменялось раньше чем "Джоджа"
sorted_terms = sorted(terms_map.keys(), key=len, reverse=True)

def replace_terms(text):
    for term in sorted_terms:
        text = text.replace(term, terms_map[term])
    return text

def clean_wikitext(text):
    # 1. ЗАЩИЩАЕМ ШАБЛОНЫ РАСПИСАНИЯ ПЛЕЙСХОЛДЕРАМИ
    season_map = {
        "Spring": "Весна", "Summer": "Лето",
        "Fall": "Осень", "Winter": "Зима", "Marriage": "Брак"
    }
    for eng, rus in season_map.items():
        text = text.replace(f'{{{{ScheduleHeader|{eng}}}}}', f'__SCHEDULE_{rus}__')

    # 2. ЗАЩИЩАЕМ ЯЧЕЙКИ ТАБЛИЦ (чтобы они стали маркированным списком)
    text = re.sub(r'\n\|-', '\n', text)  # Удаляем горизонтальные разделители
    text = re.sub(r'\n\|\s*', '\n__LIST_ITEM__', text)  # Превращаем ячейки в метки
    text = re.sub(r'\n!\s*', '\n__LIST_ITEM__', text)  # Превращаем заголовки таблиц в метки
    text = re.sub(r'\{\|.*|\|\}', '', text)  # Удаляем каркас таблиц {| и |}

    # Парсим структуру через mwparserfromhell
    parsed = mwparserfromhell.parse(text)

    # 3. ЗАЩИЩАЕМ ИЕРАРХИЮ ЗАГОЛОВКОВ
    # Находим все заголовки (== Заголовок ==) и заменяем их на безопасные текстовые метки
    for heading in parsed.filter_headings():
        level = heading.level
        title = heading.title.strip_code().strip()
        parsed.replace(heading, f"__HEADING_{level}_{title}__")

    # 4. БЕЗОПАСНАЯ ОЧИСТКА
    # Теперь безопасно вызываем очистку для всего документа
    full_text = parsed.strip_code()

    # 5. ВОССТАНАВЛИВАЕМ MARKDOWN РАЗМЕТКУ ИЗ МЕТОК
    # Превращаем метки расписаний в (###)
    full_text = re.sub(r'__SCHEDULE_(.*?)__', r'\n\n### Расписание: \1\n\n', full_text)

    # Превращаем метки заголовков MediaWiki в заголовки Markdown (##)
    full_text = re.sub(r'__HEADING_(\d+)_(.*?)__',
                       lambda m: f"\n\n{'#' * int(m.group(1))} {m.group(2)}\n\n",
                       full_text)

    # Превращаем ячейки в элементы списка (* )
    full_text = full_text.replace('__LIST_ITEM__', '* ')

    # 6. ФИНАЛЬНАЯ НОРМАЛИЗАЦИЯ (чтобы сплиттеру было удобно)
    full_text = re.sub(r' {2,}', ' ', full_text)  # Убираем двойные пробелы
    full_text = re.sub(r'\.(?=[А-Яа-яA-Za-z])', '. ', full_text)  # Чиним слипшиеся предложения (точка без пробела)
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)  # Убираем огромные пустоты

    return full_text.strip()

print("Начинаю загрузку и трансформацию базы знаний...")

# 4. Скачиваем чистый текст с вики через API
api_url = "https://ru.stardewvalleywiki.com/mediawiki/api.php"
headers = {
       "User-Agent": "TG RAG BOT"
   }

for title in pages_to_fetch:
    params = {
        "action": "query",
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "titles": title,
        "format": "json"
    }

    response = requests.get(api_url, params=params, headers=headers).json()

    pages = response.get("query", {}).get("pages", {})

    for page_id, page_data in pages.items():
        revisions = page_data.get("revisions")
        if revisions:
            original_text = revisions[0]["slots"]["main"]["*"]

            new_text = clean_wikitext(replace_terms(original_text))
            new_title = replace_terms(title)

            file_path = os.path.join(output_dir, f"{new_title}.md")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"# {new_title}\n\n{new_text}")

            print(f"Сохранен документ: {file_path}")

print("\nУспех! База знаний из 30+ документов сформирована в папке 'knowledge_base'.")