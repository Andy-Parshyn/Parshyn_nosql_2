"""04_search.py — семантичний пошук, фільтрація та порівняння метрик.

"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, models

load_dotenv()

INDEX_NAME = "arxiv-papers"
TOP_K = 5

PARQUET_PATH = "data/arxiv_subset.parquet"
EMBEDDINGS_PATH = "embeddings/embeddings.npy"


def load_specter2():
    word = models.Transformer("allenai/specter2_base", max_seq_length=512)
    pooling = models.Pooling(
        word.get_word_embedding_dimension(),  # 768
        pooling_mode_cls_token=True,
        pooling_mode_mean_tokens=False,
    )
    return SentenceTransformer(modules=[word, pooling])


def encode_query(model, text):
    """Запит → нормалізований 768-вимірний вектор (list для Pinecone)."""
    vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return vec.astype(np.float32)


def print_results(matches, df):
    if not matches:
        print("  (немає результатів)")
        return
    for rank, m in enumerate(matches, start=1):
        meta = m.get("metadata", {}) or {}
        # Повний abstract тягнемо з parquet за позицією paper_{i}; fallback — обрізаний з метаданих.
        i = _id_to_row(m.get("id", ""))
        if i is not None and 0 <= i < len(df):
            abstract = str(df.iloc[i]["abstract"])
        else:
            abstract = str(meta.get("abstract", ""))
        title = meta.get("title", "(без назви)")
        category = meta.get("category", "?")
        year = meta.get("year", "?")
        print(f"  #{rank}  score={m.get('score', 0.0):.4f}  [{category}, {year}]")
        print(f"      {title}")
        print(f"      {abstract[:200]}...")
        print()


def _id_to_row(vector_id):
    """`paper_{i}` → i (позиція в parquet). Повертає None, якщо формат інший."""
    try:
        return int(str(vector_id).split("_")[1])
    except (IndexError, ValueError):
        return None


def semantic_search(index, model, df, query, top_k=TOP_K, flt=None):
    """Чистий або фільтрований семантичний пошук через Pinecone."""
    qvec = encode_query(model, query)
    resp = index.query(
        vector=qvec.tolist(),
        top_k=top_k,
        include_metadata=True,
        filter=flt,
    )
    return resp.get("matches", [])


def demo_pure_semantic(index, model, df):
    print("=" * 70)
    print("1. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК")
    print("=" * 70)
    query = "teaching machines to recognize objects in pictures"
    print(f'Запит: "{query}"\n')
    matches = semantic_search(index, model, df, query)
    print_results(matches, df)


def demo_filtered_search(index, model, df):
    print("=" * 70)
    print("2. ПОШУК З ФІЛЬТРАЦІЄЮ (за метаданими)")
    print("=" * 70)

    # Поточний рік 2026 → «останні 5 років» = year >= 2021.
    print("--- Приклад A: reinforcement learning, останні 5 років AND category=cs.LG ---")
    query_a = "reinforcement learning"
    filter_a = {"year": {"$gte": 2021}, "category": {"$eq": "cs.LG"}}
    print(f'Запит: "{query_a}"   filter={filter_a}\n')
    matches_a = semantic_search(index, model, df, query_a, flt=filter_a)
    print_results(matches_a, df)

    print("--- Приклад B: старіші статті (year < 2015), будь-яка категорія ---")
    query_b = "reinforcement learning"
    filter_b = {"year": {"$lt": 2015}}
    print(f'Запит: "{query_b}"   filter={filter_b}\n')
    matches_b = semantic_search(index, model, df, query_b, flt=filter_b)
    print_results(matches_b, df)

    # Коротка нотатка-порівняння (для README).
    cats_a = sorted({(m.get("metadata", {}) or {}).get("category", "?") for m in matches_a})
    years_a = sorted({(m.get("metadata", {}) or {}).get("year", "?") for m in matches_a})
    years_b = sorted({(m.get("metadata", {}) or {}).get("year", "?") for m in matches_b})
    print("--- Порівняння A vs B ---")
    print(
        f"  A: усі результати з category=cs.LG (категорії: {cats_a}), "
        f"роки {years_a} (всі >= 2021)."
    )
    print(
        f"  B: фільтр лише за роком (< 2015), категорії будь-які; роки {years_b}."
    )
    print(
        "  Висновок: фільтрація за метаданими звужує видачу ще ДО ранжування за схожістю —\n"
        "  той самий запит дає зовсім різні набори статей залежно від рамок року/категорії.\n"
    )


def demo_metric_comparison(model, df):
    print("=" * 70)
    print("3. ПОРІВНЯННЯ МЕТРИК (локально, на embeddings.npy)")
    print("=" * 70)

    emb = np.load(EMBEDDINGS_PATH).astype(np.float32)  # (N, 768), нормалізовані
    print(f"Завантажено локальних ембеддингів: shape={emb.shape}")

    query = "teaching machines to recognize objects in pictures"
    print(f'Запит: "{query}"\n')
    q = encode_query(model, query)  # нормалізований 768-вектор

    # cosine: вектори нормалізовані → cos = dot, тож argsort за спаданням emb @ q.
    cos = emb @ q
    top_cos = np.argsort(-cos)[:TOP_K]

    # dot product: для нормалізованих векторів збігається з cosine.
    dot = emb @ q
    top_dot = np.argsort(-dot)[:TOP_K]

    # L2 distance: чим менше — тим ближче, тож argsort за зростанням.
    l2 = np.linalg.norm(emb - q, axis=1)
    top_l2 = np.argsort(l2)[:TOP_K]

    print("--- Cosine similarity (топ-5) ---")
    for rank, i in enumerate(top_cos, start=1):
        print(f"  #{rank}  {cos[i]:.4f}  {df.iloc[i]['title']}")
    print()

    print("--- Dot product (топ-5) ---")
    for rank, i in enumerate(top_dot, start=1):
        print(f"  #{rank}  {dot[i]:.4f}  {df.iloc[i]['title']}")
    print()

    print("--- L2 distance (топ-5) ---")
    for rank, i in enumerate(top_l2, start=1):
        print(f"  #{rank}  {l2[i]:.4f}  {df.iloc[i]['title']}")
    print()

    # Нотатка-порівняння (для README).
    cos_eq_dot = list(top_cos) == list(top_dot)
    l2_eq_cos = list(top_l2) == list(top_cos)
    print("--- Нотатка ---")
    print(f"  cosine == dot (топ-5 збігається)? {cos_eq_dot}")
    print(f"  L2 == cosine (топ-5 збігається)?  {l2_eq_cos}")
    print(
        "  Пояснення: вектори нормалізовані (||v||=1), тому dot(a,q)=cos(a,q) — топ-5 ідентичні.\n"
        "  Для одиничних векторів ||a-q||^2 = 2 - 2*cos(a,q), отже L2 — монотонно спадна функція\n"
        "  від cosine → ранжування L2 (за зростанням відстані) теж збігається з cosine.\n"
    )


def main():
    print("Підключення до Pinecone та завантаження моделі/даних...\n")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    model = load_specter2()
    df = pd.read_parquet(PARQUET_PATH)  # повні abstract'и; paper_{i} → df.iloc[i]
    print(f"Індекс: {INDEX_NAME} | статей у parquet: {len(df)}\n")

    demo_pure_semantic(index, model, df)
    demo_filtered_search(index, model, df)
    demo_metric_comparison(model, df)

    print("Готово.")


if __name__ == "__main__":
    main()
