"""06_hybrid_search.py — гібридний пошук (BM25 + вектори) через Reciprocal Rank Fusion.

Частина 5 завдання. Будуємо локальний BM25-індекс по всьому корпусу, окремо робимо
векторний пошук через Pinecone (`arxiv-papers`), і зливаємо обидва ранкінги канонічною
формулою Cormack RRF: score(d) = Σ_методи 1/(k + rank_d), rank з 1, k = 60.

"""

import os
import re
import math

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, models

load_dotenv()

# --- Константи (SPEC §6, §7) ---
INDEX_NAME = "arxiv-papers"
TOP_K_FUSION = 10   # широка вибірка від кожного методу, щоб RRF мав що пере-ранжувати
DISPLAY_K = 5       # фінальна видача
RRF_K = 60          # канонічний k Cormack


def load_specter2():

    word = models.Transformer("allenai/specter2_base", max_seq_length=512)
    pooling = models.Pooling(
        word.get_word_embedding_dimension(),   # 768
        pooling_mode_cls_token=True,
        pooling_mode_mean_tokens=False,
    )
    return SentenceTransformer(modules=[word, pooling])


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def build_bm25(df):
    """Локальний BM25-індекс по корпусу `title + " " + abstract` усіх статей.

    """
    corpus = [
        f"{row.title} {row.abstract}"
        for row in df.itertuples(index=False)
    ]
    tokenized_corpus = [tokenize(doc) for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def bm25_search(bm25, query, top_k):
    """Повертає ранкований список df-row-індексів (int) за BM25-скором."""
    scores = bm25.get_scores(tokenize(query))
    # argsort за спаданням; беремо top_k
    order = np.argsort(scores)[::-1][:top_k]
    return [int(i) for i in order]


def vector_search(index, model, query, top_k):
    """Векторний пошук через Pinecone. Повертає список df-row-індексів (int).

    """
    vec = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].tolist()
    res = index.query(vector=vec, top_k=top_k, include_metadata=True)
    indices = []
    for match in res["matches"]:
        # id виду "paper_{i}" → i = int(id.split("_")[1])
        indices.append(int(match["id"].split("_")[1]))
    return indices


def hybrid_search(bm25, index, model, query, top_k):
    """Гібридний пошук через RRF.

    Беремо TOP_K_FUSION кандидатів від BM25 і від векторного пошуку, зливаємо
    канонічною формулою Cormack: score(d) = Σ 1/(k + rank), rank з 1, по обох списках.
    Повертає список (df-row-index, rrf_score), відсортований за спаданням, довжиною top_k.
    """
    bm25_ranking = bm25_search(bm25, query, TOP_K_FUSION)
    vector_ranking = vector_search(index, model, query, TOP_K_FUSION)

    scores = {}
    for ranking in (bm25_ranking, vector_ranking):
        for rank, doc_idx in enumerate(ranking, start=1):   # rank з 1
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (RRF_K + rank)

    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return fused[:top_k]


def fmt_row(df, doc_idx):
    """`title | category | year` для рядка df.iloc[doc_idx]."""
    row = df.iloc[doc_idx]
    return f"{row.title}  |  {row.category}  |  {row.year}"


def print_results(df, label, indices, scores=None):
    """Друк ранкованого списку. Якщо передано scores — показуємо їх (для hybrid/RRF)."""
    print(f"\n  --- {label} ---")
    for rank, doc_idx in enumerate(indices, start=1):
        if scores is not None:
            print(f"  {rank}. [RRF={scores[rank - 1]:.5f}] {fmt_row(df, doc_idx)}")
        else:
            print(f"  {rank}. {fmt_row(df, doc_idx)}")


def main():
    print("=" * 80)
    print("ЧАСТИНА 5 — Гібридний пошук (BM25 + вектори) через RRF")
    print("=" * 80)

    # --- Setup ---
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    print("Завантаження моделі SPECTER2 (CLS pooling)...")
    model = load_specter2()
    df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)
    print(f"Статей у корпусі: {len(df)}")

    print("Побудова локального BM25-індексу (title + abstract)...")
    bm25 = build_bm25(df)
    print(f"BM25-індекс готовий: {len(df)} документів.")

    # --- Три демо-запити (рівно ці, SPEC §7) ---
    queries = [
        ("точний термін", "BERT fine-tuning"),
        ("ім'я автора", "Yann LeCun convolutional networks"),
        ("перефраз", "making computers understand human emotions from text"),
    ]

    for kind, query in queries:
        print("\n" + "=" * 80)
        print(f"ЗАПИТ ({kind}): \"{query}\"")
        print("=" * 80)

        bm25_idx = bm25_search(bm25, query, DISPLAY_K)
        vec_idx = vector_search(index, model, query, DISPLAY_K)
        hybrid = hybrid_search(bm25, index, model, query, DISPLAY_K)
        hybrid_idx = [doc_idx for doc_idx, _ in hybrid]
        hybrid_scores = [score for _, score in hybrid]

        print_results(df, "ТОП-5 BM25", bm25_idx)
        print_results(df, "ТОП-5 VECTOR", vec_idx)
        print_results(df, "ТОП-5 HYBRID (RRF)", hybrid_idx, scores=hybrid_scores)

        # Компактний блок для порівняльної таблиці 3×3 (легко скопіювати)
        print("\n  >>> Для таблиці (title тільки):")
        print(f"      BM25:   {[df.iloc[i].title for i in bm25_idx]}")
        print(f"      VECTOR: {[df.iloc[i].title for i in vec_idx]}")
        print(f"      HYBRID: {[df.iloc[i].title for i in hybrid_idx]}")

    print("\n" + "=" * 80)
    print("Готово. RRF k=60, по 10 кандидатів від кожного методу, фінально топ-5.")
    print("=" * 80)


if __name__ == "__main__":
    main()
