"""03_load_to_pinecone.py — завантаження ембеддингів у Pinecone (індекс `arxiv-papers`).

Читає parquet-підмножину та ембеддинги, створює serverless-індекс
`arxiv-papers` (dim=768, cosine, aws/us-east-1) і робить batch-upsert по 200 векторів
з метаданими.
"""

import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200


def main():
    # --- Клієнт Pinecone (ключ лише з оточення, не хардкодимо) ---
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # --- Створення індексу (ідемпотентно) ---
    if INDEX_NAME not in pc.list_indexes().names():
        print(f"Створюю індекс '{INDEX_NAME}' (dim={VECTOR_DIM}, metric=cosine, aws/us-east-1)...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Дочекатись готовності індексу
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            print("  ...очікую готовності індексу")
            time.sleep(1)
        print(f"Індекс '{INDEX_NAME}' створено й готовий.")
    else:
        print(f"Індекс '{INDEX_NAME}' уже існує — використовую наявний.")

    # --- Завантаження даних ---
    df = pd.read_parquet(INPUT_PARQUET)
    emb = np.load(INPUT_EMBEDDINGS)
    print(f"Завантажено: {len(df)} рядків parquet, ембеддинги {emb.shape}")

    assert len(df) == emb.shape[0], (
        f"Кількість рядків parquet ({len(df)}) != кількість ембеддингів ({emb.shape[0]})"
    )
    assert emb.shape[1] == VECTOR_DIM, (
        f"Розмірність ембеддингів ({emb.shape[1]}) != VECTOR_DIM ({VECTOR_DIM})"
    )

    index = pc.Index(INDEX_NAME)

    # --- Підготовка та upsert батчами по 200 ---
    n = len(df)
    print(f"Завантажую {n} векторів у '{INDEX_NAME}' батчами по {BATCH_SIZE}...")
    for start in tqdm(range(0, n, BATCH_SIZE), desc="upsert"):
        end = min(start + BATCH_SIZE, n)
        vectors = []
        for i in range(start, end):
            row = df.iloc[i]
            metadata = {
                "arxiv_id": str(row.id),
                "title": str(row.title),
                "abstract": str(row.abstract)[:500],
                "authors": str(row.authors)[:200],
                "year": int(row.year),
                "category": str(row.category),
            }
            vectors.append(
                {
                    "id": f"paper_{i}",
                    "values": emb[i].tolist(),
                    "metadata": metadata,
                }
            )
        index.upsert(vectors=vectors)

    # --- Підсумок ---
    stats = index.describe_index_stats()
    print("\nindex.describe_index_stats():")
    print(stats)
    print(f"\nTotal vector count: {stats['total_vector_count']}")


if __name__ == "__main__":
    main()
