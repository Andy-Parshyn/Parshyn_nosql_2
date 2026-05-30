"""Крок 2 — ембеддинги.
Читаємо підмножину з parquet, будуємо тексти `title [SEP] abstract`
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, models

load_dotenv()

PARQUET_FILE = "data/arxiv_subset.parquet"
EMBEDDINGS_FILE = "embeddings/embeddings.npy"


def load_specter2():
    """Будуємо SPECTER2 з явним CLS pooling.

    """
    word = models.Transformer("allenai/specter2_base", max_seq_length=512)
    pooling = models.Pooling(
        word.get_word_embedding_dimension(),  # 768
        pooling_mode_cls_token=True,
        pooling_mode_mean_tokens=False,
    )
    return SentenceTransformer(modules=[word, pooling])


def main():
    df = pd.read_parquet(PARQUET_FILE)

    # Текст для кодування: заголовок [SEP] анотація (токен [SEP] обов'язковий).
    texts = [f"{t} [SEP] {a}" for t, a in zip(df["title"], df["abstract"])]

    print(f"Текстів для кодування: {len(texts)}")

    model = load_specter2()

    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print(f"\nЗакодовано текстів: {len(emb)}")
    print(f"Розмірність ембеддингу: {emb.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(emb[0]):.4f}")

    os.makedirs("embeddings", exist_ok=True)
    np.save(EMBEDDINGS_FILE, emb.astype(np.float32))
    print(f"\nЗбережено в {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
