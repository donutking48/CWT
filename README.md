# Conversations with Tyler — Semantic Search

A fully local semantic-search web app over the entire [Conversations with Tyler](https://conversationswithtyler.com/episodes/)
transcript archive. Ask a question, get a synthesized, **cited** answer drawn
from the actual episode transcripts.

- **Scrape** every episode transcript into a local SQLite database.
- **Embed** each chunk with OpenAI `text-embedding-3-small` and build a FAISS vector index.
- **Search** via a FastAPI backend that retrieves the top matches and asks
  Anthropic `claude-sonnet-4-5` to synthesize a grounded answer.
- **UI**: a single-page frontend served by the same FastAPI process.

Everything runs locally; no external databases or cloud storage.

---

## A note on the embedding model

The original brief suggested embedding via `anthropic.Client().embeddings.create()`,
but Anthropic's SDK has no embeddings endpoint. This project embeds with
OpenAI's **`text-embedding-3-small`** (via the **`openai`** SDK, `OPENAI_API_KEY`)
and uses the **`anthropic`** SDK only for answer synthesis (`ANTHROPIC_API_KEY`).

---

## Setup

Requires Python 3.9+.

```bash
cd cwt-search
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="your-openai-key"        # for embeddings
export ANTHROPIC_API_KEY="your-anthropic-key"  # for answer synthesis
```

Get an OpenAI key at https://platform.openai.com/ and an Anthropic key at
https://console.anthropic.com/.

---

## Run the pipeline

The pipeline is re-runnable and idempotent — re-running only does new work.

```bash
# 1. Scrape transcripts -> data/cwt.db
python scrape.py
#    options: --limit N (test on N episodes), --force (re-scrape all)

# 2. Embed chunks (text-embedding-3-small) + build FAISS index
python index.py
#    options: --reembed (recompute all embeddings)
```

`scrape.py` honors `robots.txt` and sleeps 1s between requests. A full scrape of
~285 episodes takes several minutes.

**Quick smoke test** (no API keys needed for scraping):

```bash
python scrape.py --limit 3
```

---

## Launch the app

```bash
uvicorn app:app --reload
```

Open http://127.0.0.1:8000 — the FAISS index and chunk metadata are loaded into
memory at startup for fast queries.

---

## How it works

| File                | Phase | Responsibility |
|---------------------|-------|----------------|
| `config.py`         | —     | Shared paths, models, chunk params, SQLite schema |
| `scrape.py`         | 1     | Scrape index + transcripts, clean, chunk, store in SQLite |
| `index.py`          | 2     | Embed chunks (text-embedding-3-small), build & persist FAISS index |
| `app.py`            | 3     | FastAPI `/search` endpoint + static frontend |
| `static/index.html` | 3     | Single-page UI (plain HTML/CSS/JS) |

**Chunking**: transcripts are split into ~400-token segments with 50-token
overlap (approximated on word counts), preserving `SPEAKER:` labels.

**Retrieval**: query embedded with `text-embedding-3-small`, cosine similarity
via a normalized `IndexFlatIP` FAISS index, top-k chunks passed to Claude with a
grounded prompt that forbids speculation and requires citations.

### Data layout

```
data/
  cwt.db        # SQLite: episodes + chunks (+ embeddings as BLOBs)
  cwt.faiss     # FAISS index (one row per chunk)
  cwt_ids.npy   # chunk ids aligned to FAISS rows
```

### `/search` API

```bash
curl -s http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "What does Tyler think about economic growth?"}' | python -m json.tool
```

Returns `{ "answer": "...", "citations": [ { "title", "guest",
"episode_number", "url", "chunk_index", "score", "excerpt" }, ... ] }`.

---

## Re-running / refreshing

- New episodes: re-run `python scrape.py` (cached episodes are skipped), then
  `python index.py` (only new chunks are embedded; the index is rebuilt).
- Force a full refresh: `python scrape.py --force && python index.py --reembed`.
