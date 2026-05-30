"""Крок 1 — підготовка даних.

Стрімимо сирий JSONL-дамп arXiv (`arxiv-metadata-oai-snapshot.json`, ~4.9 ГБ)
рядок за рядком і формуємо РЕПРЕЗЕНТАТИВНУ підмножину з ~MAX_RECORDS статей.
"""

import json
import os
import random

import pandas as pd
from tqdm import tqdm

INPUT_FILE = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
CS_TARGET = 6_000                       # статей з основною категорією cs.* / stat.ML
OTHER_TARGET = MAX_RECORDS - CS_TARGET  # решта категорій (для різноманіття + фільтра B)
SEED = 42                               # відтворюваність вибірки


def extract_year(paper):

    try:
        created = paper["versions"][0]["created"]
        return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        try:
            return int(paper["update_date"][:4])
        except (IndexError, ValueError, KeyError):
            return 0


def format_authors(paper):

    parsed = paper.get("authors_parsed")
    if parsed:
        names = []
        for author in parsed[:10]:
            last = author[0].strip()
            first = author[1].strip() if len(author) > 1 else ""
            initial = f" {first[0]}." if first else ""
            names.append(f"{last}{initial}")
        return ", ".join(names)
    return paper.get("authors", "")


def clean_text(text):
    return text.replace("\n", " ").replace("\\n", " ").strip()


def is_cs(primary_category):
    """Чи це CS/ML-категорія (cs.* або stat.ML)."""
    return primary_category.startswith("cs.") or primary_category == "stat.ML"


def build_record(paper, primary_category):
    return {
        "id": paper.get("id", ""),
        "title": clean_text(paper.get("title", "")),
        "abstract": clean_text(paper.get("abstract", "")),
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category,
    }


def reservoir_add(reservoir, target, seen_count, item):
    """Класичний алгоритм reservoir sampling (R) на місці.
    `seen_count` — скільки прийнятних елементів цього потоку вже бачили (включно з поточним).
    """
    if len(reservoir) < target:
        reservoir.append(item)
    else:
        j = random.randint(0, seen_count - 1)
        if j < target:
            reservoir[j] = item


def main():
    os.makedirs("data", exist_ok=True)
    random.seed(SEED)

    cs_reservoir, other_reservoir = [], []
    cs_seen = other_seen = 0
    total_lines = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Стрімимо дамп arXiv"):
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = paper.get("title", "")
            abstract = paper.get("abstract", "")
            if not abstract or not title:
                continue

            primary_category = paper.get("categories", "unknown").split()[0]

            # Зберігаємо повний запис одразу (вибірка невелика — пам'ять не проблема).
            record = build_record(paper, primary_category)

            if is_cs(primary_category):
                cs_seen += 1
                reservoir_add(cs_reservoir, CS_TARGET, cs_seen, record)
            else:
                other_seen += 1
                reservoir_add(other_reservoir, OTHER_TARGET, other_seen, record)

    records = cs_reservoir + other_reservoir
    random.shuffle(records)

    df = pd.DataFrame(records)

    print(f"\nОброблено рядків дампу: {total_lines:,}")
    print(f"Прийнятних CS/ML-статей у потоці: {cs_seen:,} → у вибірці: {len(cs_reservoir):,}")
    print(f"Прийнятних інших статей у потоці: {other_seen:,} → у вибірці: {len(other_reservoir):,}")
    print(f"Завантажено статей (разом): {len(df)}")

    print("\nТоп-10 категорій:")
    print(df["category"].value_counts().head(10))

    print("\nРозподіл за роками (5-річні бакети):")
    buckets = (df["year"] // 5 * 5).value_counts().sort_index()
    print(buckets)

    # Діагностика для демо-запитів (Частина 3): чи вистачить даних для фільтрів.
    n_cslg = int((df["category"] == "cs.LG").sum())
    n_cslg_recent = int(((df["category"] == "cs.LG") & (df["year"] >= 2021)).sum())
    n_old = int((df["year"] < 2015).sum())
    print("\nПеревірка придатності для демо-фільтрів:")
    print(f"  cs.LG усього: {n_cslg}")
    print(f"  cs.LG та year>=2021 (фільтр A): {n_cslg_recent}")
    print(f"  year<2015 (фільтр B): {n_old}")
    print(f"  роки: min={int(df['year'].min())}, max={int(df['year'].max())}")

    print("\nПриклад запису:")
    print(df.iloc[0].to_dict())

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nЗбережено в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
