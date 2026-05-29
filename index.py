"""Phase 2 - embed chunks with OpenAI `text-embedding-3-small` and build a FAISS index.

Embeddings use the `openai` SDK (set OPENAI_API_KEY). Answer synthesis (app.py)
uses Anthropic.

Idempotent: only chunks missing an embedding are sent to the API; the FAISS
index is rebuilt from all stored embeddings each run.

Usage:
  export OPENAI_API_KEY=...
  python index.py
  python index.py --reembed     # recompute every embedding from scratch
"""
from __future__ import annotations

import argparse
import struct
import sys

import numpy as np

import config

try:
    import faiss
except ImportError:  # pragma: no cover
    print("faiss not installed. Run: pip install faiss-cpu")
    raise

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    print("openai not installed. Run: pip install openai")
    raise


BATCH = 128  # chunks per embedding request


def pack(vec: np.ndarray) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec.astype(np.float32))


def unpack(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def embed_missing(conn, reembed: bool) -> int:
    client = OpenAI()  # reads OPENAI_API_KEY

    if reembed:
        conn.execute("UPDATE chunks SET embedding = NULL")
        conn.commit()

    rows = conn.execute(
        "SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id"
    ).fetchall()
    if not rows:
        print("All chunks already embedded.")
        return 0

    print(f"Embedding {len(rows)} chunks with {config.EMBED_MODEL} ...")
    done = 0
    for start in range(0, len(rows), BATCH):
        batch = rows[start : start + BATCH]
        texts = [r["text"] for r in batch]
        result = client.embeddings.create(model=config.EMBED_MODEL, input=texts)
        for row, item in zip(batch, result.data):
            vec = item.embedding
            conn.execute(
                "UPDATE chunks SET embedding = ? WHERE id = ?",
                (pack(np.asarray(vec, dtype=np.float32)), row["id"]),
            )
        conn.commit()
        done += len(batch)
        print(f"  embedded {done}/{len(rows)}")
    return done


def build_index(conn) -> None:
    rows = conn.execute(
        "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id"
    ).fetchall()
    if not rows:
        print("No embeddings to index. Run scrape.py and embedding step first.")
        return

    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    vectors = np.vstack([unpack(r["embedding"]) for r in rows]).astype(np.float32)

    # Cosine similarity via inner product on L2-normalized vectors.
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, str(config.FAISS_INDEX_PATH))
    np.save(config.FAISS_IDS_PATH, ids)
    print(f"Built FAISS index: {index.ntotal} vectors, dim {vectors.shape[1]}")
    print(f"  -> {config.FAISS_INDEX_PATH}")
    print(f"  -> {config.FAISS_IDS_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reembed", action="store_true", help="recompute all embeddings")
    args = parser.parse_args()

    conn = config.get_db()
    embed_missing(conn, args.reembed)
    build_index(conn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
