"""Shared configuration and helpers for the Conversations with Tyler search app.

Centralizes paths, model names, and chunking parameters so that
scrape.py, index.py, and app.py all agree on the single source of truth.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

# --- Paths -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "cwt.db"
FAISS_INDEX_PATH = DATA_DIR / "cwt.faiss"
FAISS_IDS_PATH = DATA_DIR / "cwt_ids.npy"  # chunk ids aligned with faiss rows

STATIC_DIR = BASE_DIR / "static"

# --- Source site -------------------------------------------------------------
BASE_URL = "https://conversationswithtyler.com"
EPISODES_INDEX_URL = f"{BASE_URL}/episodes/"
USER_AGENT = "cwt-search-bot/1.0 (local research; respects robots.txt)"
REQUEST_DELAY_SECONDS = 1.0  # crawl etiquette

# --- Chunking ----------------------------------------------------------------
# Tokens run roughly ~1.3 per whitespace word for English prose.
# We chunk on words and convert the token targets accordingly.
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 50
TOKENS_PER_WORD = 1.3
CHUNK_WORDS = int(CHUNK_TOKENS / TOKENS_PER_WORD)      # ~307 words
OVERLAP_WORDS = int(OVERLAP_TOKENS / TOKENS_PER_WORD)  # ~38 words

# --- Models ------------------------------------------------------------------
# Embeddings use OpenAI's `text-embedding-3-small` via the `openai` SDK
# (OPENAI_API_KEY). Answer synthesis uses Anthropic (ANTHROPIC_API_KEY).
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536  # text-embedding-3-small output dimensionality
SYNTH_MODEL = "claude-sonnet-4-5"

TOP_K = 8  # chunks retrieved per query


def get_db(path: Path = DB_PATH) -> sqlite3.Connection:
    """Open the SQLite DB with sane defaults and ensure the schema exists."""
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS episodes (
            url            TEXT PRIMARY KEY,
            title          TEXT NOT NULL,
            guest          TEXT,
            episode_number INTEGER,
            transcript     TEXT,
            scraped_at     TEXT
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_url TEXT NOT NULL REFERENCES episodes(url) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            text        TEXT NOT NULL,
            embedding   BLOB,
            UNIQUE(episode_url, chunk_index)
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_episode ON chunks(episode_url);
        """
    )
    conn.commit()
