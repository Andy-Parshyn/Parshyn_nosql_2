"""
Частина 5 — Чанкінг анотацій та пошук по чанках.

Беремо 30 статей із найдовшими анотаціями, ріжемо кожну анотацію двома способами:
  - fixed:    вікна по ~100 слів з overlap 20 слів;
  - semantic: склеювання речень (regex по .?!) поки сумарно < ~150 слів.
Кожну стратегію вантажимо у власний Pinecone-індекс і порівнюємо пошук по чанках.

"""

import os
import re
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer, models

load_dotenv()

# --- Константи ---
PARQUET_PATH = "data/arxiv_subset.parquet"
N_ARTICLES = 30                      # скільки найдовших анотацій беремо
INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"
DIMENSION = 768
BATCH_SIZE = 200
TOP_K = 5
TEST_QUERIES = [
    "graph neural networks for molecules",
    "transformer attention mechanism",
]


# --- Модель (SPEC §2: явний CLS pooling, бо SPECTER2 навчений на CLS) ---
def load_specter2():
    word = models.Transformer("allenai/specter2_base", max_seq_length=512)
    pooling = models.Pooling(
        word.get_word_embedding_dimension(),   # 768
        pooling_mode_cls_token=True,
        pooling_mode_mean_tokens=False,
    )
    return SentenceTransformer(modules=[word, pooling])


# --- Стратегії чанкінгу ---
def fixed_chunks(text, size=100, overlap=20):
    """Фіксовані вікна по `size` слів з overlap `overlap` слів між сусідніми чанками."""
    words = text.split()
    if not words:
        return []
    step = size - overlap          # на скільки слів зсуваємось щоразу
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break                  # останнє вікно вже покрило хвіст тексту
    return chunks


def semantic_chunks(text, max_words=150):
    """Ділимо на речення (по .?!) і жадібно склеюємо, поки < ~max_words — речення не ріжемо."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    chunks = []
    current = []
    current_len = 0
    for sent in sentences:
        n_words = len(sent.split())
        # якщо додавання речення перевищує ліміт — закриваємо поточний чанк
        if current and current_len + n_words > max_words:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sent)
        current_len += n_words
    if current:
        chunks.append(" ".join(current))
    return chunks


# --- Pinecone helpers ---
def ensure_index(pc, name):
    """Створює індекс (dim 768, cosine, aws/us-east-1) якщо нема, чекає поки ready."""
    if name not in pc.list_indexes().names():
        print(f"Створюю індекс '{name}'...")
        pc.create_index(
            name=name,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)
    print(f"Індекс '{name}' готовий.")
    return pc.Index(name)


def build_chunk_vectors(df_top, model, chunker):
    """Для кожної статті ріжемо abstract заданою стратегією, ембеддимо та формуємо вектори."""
    vectors = []
    for row in df_top.itertuples(index=False):
        chunks = chunker(str(row.abstract))
        if not chunks:
            continue
        embeddings = model.encode(
            chunks,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        for n, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            vectors.append({
                "id": f"{row.id}__c{n}",
                "values": emb.tolist(),
                "metadata": {
                    "arxiv_id": str(row.id),
                    "title": str(row.title),
                    "chunk_text": chunk[:500],
                    "chunk_id": int(n),
                    "year": int(row.year),
                    "category": str(row.category),
                },
            })
    return vectors


def upsert_vectors(index, vectors, label):
    """Upsert батчами по BATCH_SIZE з прогрес-баром."""
    for i in tqdm(range(0, len(vectors), BATCH_SIZE), desc=f"upsert {label}"):
        index.upsert(vectors=vectors[i:i + BATCH_SIZE])


# --- Пошук по чанках ---
def chunk_search(model, index_fixed, index_semantic, queries, top_k=TOP_K):
    """Для кожного тестового запиту друкує топ-k чанків з fixed та semantic індексів."""
    for query in queries:
        q_emb = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].tolist()

        print("\n" + "=" * 70)
        print(f"ЗАПИТ: {query}")
        print("=" * 70)

        for label, index in (("FIXED", index_fixed), ("SEMANTIC", index_semantic)):
            res = index.query(vector=q_emb, top_k=top_k, include_metadata=True)
            print(f"\n--- {label} (top-{top_k}) ---")
            for match in res["matches"]:
                meta = match["metadata"]
                fragment = str(meta.get("chunk_text", ""))[:200]
                print(f"  score={match['score']:.4f} | {meta.get('title', '')}")
                print(f"     chunk#{int(meta.get('chunk_id', 0))}: {fragment}")


def main():
    df = pd.read_parquet(PARQUET_PATH)
    model = load_specter2()
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # 1. 30 статей із найдовшими анотаціями (за к-стю слів)
    word_counts = df["abstract"].fillna("").str.split().str.len()
    df_top = df.loc[word_counts.sort_values(ascending=False).head(N_ARTICLES).index].copy()
    print(f"Обрано {len(df_top)} статей із найдовшими анотаціями "
          f"({int(word_counts.loc[df_top.index].min())}–"
          f"{int(word_counts.loc[df_top.index].max())} слів).")

    # 2–3. Готуємо чанки обома стратегіями та індекси
    fixed_vectors = build_chunk_vectors(df_top, model, fixed_chunks)
    semantic_vectors = build_chunk_vectors(df_top, model, semantic_chunks)
    print(f"FIXED chunking:    {len(fixed_vectors)} чанків")
    print(f"SEMANTIC chunking: {len(semantic_vectors)} чанків")

    index_fixed = ensure_index(pc, INDEX_FIXED)
    index_semantic = ensure_index(pc, INDEX_SEMANTIC)

    # 4–5. Upsert у відповідні індекси
    upsert_vectors(index_fixed, fixed_vectors, INDEX_FIXED)
    upsert_vectors(index_semantic, semantic_vectors, INDEX_SEMANTIC)

    print("\nСтатистика індексів:")
    print(f"  {INDEX_FIXED}:    {index_fixed.describe_index_stats()['total_vector_count']} векторів")
    print(f"  {INDEX_SEMANTIC}: {index_semantic.describe_index_stats()['total_vector_count']} векторів")

    # 6. Пошук по чанках для тестових запитів
    chunk_search(model, index_fixed, index_semantic, TEST_QUERIES)


if __name__ == "__main__":
    main()
