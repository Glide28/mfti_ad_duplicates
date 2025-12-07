import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Set, Tuple

# -------- Параметры алгоритма --------
SIMILARITY_THRESHOLD: float = 0.8
USE_PREPROCESSING: bool = True

CATALOG_FILE = "catalog.txt"
NEW_ITEMS_FILE = "new_items.txt"
OUTPUT_FILE = "duplicates.json"

# -------- Предобработка текста --------
# Синонимы / нормализация отдельных слов
SYNONYM_MAP = {
    # объём памяти
    "гб": "gb",
    "гигабайт": "gb",
    "гбайт": "gb",
    "gb": "gb",

    # дюймы
    "дюйм": "inch",
    "дюйма": "inch",
    "дюймов": "inch",
    '\"': "inch",
    '"': "inch",
    "inch": "inch",

    # цвета
    "черный": "black",
    "чёрный": "black",
    "black": "black",
    "синий": "blue",
    "голубой": "blue",
    "blue": "blue",

    # типы устройств
    "смартфон": "smartphone",
    "телефон": "smartphone",
    "watch": "watch",
    "часы": "watch",

    # роботы-пылесосы
    "робот-пылесос": "robotvacuum",
    "роботпылесос": "robotvacuum",
    "робот": "robot",
    "пылесос": "vacuum",
    "vacuum": "vacuum",
    "cleaner": "vacuum",
}

# "Слабые" токены, которые не сильно помогают отличать товары
STOPWORDS = {
    "gb",
    "smartphone",
    "watch",
    "inch",
}

def normalize_text(text: str) -> List[str]:
    """
        Нормализация строки:
        - нижний регистр
        - замена некоторых слов/синонимов
        - разбиение на токены (в том числе разделение "256gb" -> "256", "gb")
        Возвращает список токенов.
    """
    text = text.lower()

    # типичные составные конструкции приводит к одному виду
    text = text.replace("robot vacuum cleaner", "robotvacuum")
    text = text.replace("robot vacuum", "robotvacuum")
    text = text.replace("робот-пылесос", "роботпылесос")

    # первичная разбивка (слова/числа)
    raw_tokens = re.findall(r"\w+", text, flags=re.UNICODE)

    tokens: List[str] = []
    for tok in raw_tokens:
        # дополнительно режет токены вида "256gb" на ["256", "gb"]
        subtokens = re.findall(r"\d+|[a-zа-яё]+", tok, flags=re.UNICODE)
        if not subtokens:
            subtokens = [tok]

        for sub in subtokens:
            norm = SYNONYM_MAP.get(sub, sub)

            # отбрасывает "слабые" токены
            if norm in STOPWORDS:
                continue

            tokens.append(norm)

    return tokens

def get_tokens(text: str) -> Set[str]:
    """Возвращает множество токенов: либо с предобработкой, либо простая разбивка."""
    if USE_PREPROCESSING:
        tokens = normalize_text(text)
    else:
        tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    return set(tokens)

# -------- Модель товара -----------
@dataclass
class Product:
    pid: str
    title: str
    tokens: Set[str]

# -------- Метрика схожести --------
def jaccard_similarity(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    if not tokens_a and not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    if inter == 0:
        return 0.0
    union = len(tokens_a | tokens_b)
    return inter / union

# -------- Чтение входных данных ---
def load_products(path: str) -> List[Product]:
    """
        Читает файл формата:
            ID<TAB>Название товара
        или:
            ID Название товара (разделены пробелами)
        и возвращает список Product.
    """
    products: List[Product] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Сначала пробуем разделить по табу
            if "\t" in line:
                pid, title = line.split("\t", maxsplit=1)
            else:
                # fallback: разделяем по первому пробелу
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                pid, title = parts

            tokens = get_tokens(title)
            products.append(Product(pid=pid, title=title, tokens=tokens))
    return products

# -------- Построение индекса каталога --------
def build_token_index(catalog: List[Product]) -> Dict[str, Set[int]]:
    """
        Строит инвертированный индекс:
            токен -> множество индексов catalog, где этот токен встречается.
    """
    index: Dict[str, Set[int]] = defaultdict(set)
    for i, prod in enumerate(catalog):
        for tok in prod.tokens:
            index[tok].add(i)
    return index

# -------- Поиск дубликатов -------------------
def find_duplicates(
    catalog: List[Product],
    new_items: List[Product],
    token_index: Dict[str, Set[int]],
    threshold: float,
) -> Dict[str, List[Dict[str, object]]]:
    """
        Для каждого нового товара ищет потенциальные дубликаты в каталоге.
        Возвращает словарь:
            new_id -> список {catalog_id, similarity_score}
    """
    result: Dict[str, List[Dict[str, object]]] = {}

    for new_prod in new_items:
        candidates: Set[int] = set()
        # Собираем все товары из каталога, с которыми новый делит хотя бы один токен
        for tok in new_prod.tokens:
            if tok in token_index:
                candidates |= token_index[tok]

        matches: List[Tuple[str, float]] = []

        for idx in candidates:
            cat_prod = catalog[idx]
            score = jaccard_similarity(new_prod.tokens, cat_prod.tokens)
            if score >= threshold:
                matches.append((cat_prod.pid, score))

        # сортирует по убыванию похожести, затем по ID
        matches.sort(key=lambda x: (-x[1], x[0]))

        result[new_prod.pid] = [
            {"catalog_id": cid, "similarity_score": round(score, 4)}
            for cid, score in matches
        ]

    return result

# -------- Запуск -----------------------------
def main() -> None:
    catalog = load_products(CATALOG_FILE)
    new_items = load_products(NEW_ITEMS_FILE)

    token_index = build_token_index(catalog)

    duplicates = find_duplicates(
        catalog=catalog,
        new_items=new_items,
        token_index=token_index,
        threshold=SIMILARITY_THRESHOLD,
    )

    print(json.dumps(duplicates, ensure_ascii=False, indent=2))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(duplicates, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()