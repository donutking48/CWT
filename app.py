"""Phase 3 - FastAPI app: semantic search + grounded answer synthesis.

Startup loads the FAISS index and chunk metadata into memory. /search embeds the
query with OpenAI `text-embedding-3-small`, retrieves the top-k chunks, and asks
Anthropic `claude-sonnet-4-5` to synthesize a grounded, cited answer.

Run:
  export OPENAI_API_KEY=...
  export ANTHROPIC_API_KEY=...
  uvicorn app:app --reload
"""
from __future__ import annotations

import struct
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config

import faiss
from openai import OpenAI
import anthropic


STATE: dict = {}


def unpack(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def load_state() -> None:
    if not config.FAISS_INDEX_PATH.exists():
        raise RuntimeError(
            f"FAISS index not found at {config.FAISS_INDEX_PATH}. "
            "Run `python scrape.py` then `python index.py` first."
        )
    STATE["index"] = faiss.read_index(str(config.FAISS_INDEX_PATH))
    STATE["ids"] = np.load(config.FAISS_IDS_PATH)

    conn = config.get_db()
    chunks: dict[int, dict] = {}
    for row in conn.execute(
        """SELECT c.id, c.episode_url, c.chunk_index, c.text,
                  e.title, e.guest, e.episode_number
           FROM chunks c JOIN episodes e ON e.url = c.episode_url"""
    ):
        chunks[row["id"]] = dict(row)
    conn.close()
    STATE["chunks"] = chunks

    STATE["openai"] = OpenAI()                  # OPENAI_API_KEY
    STATE["anthropic"] = anthropic.Anthropic()  # ANTHROPIC_API_KEY
    print(f"Loaded {STATE['index'].ntotal} vectors / {len(chunks)} chunks into memory.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_state()
    yield
    STATE.clear()


app = FastAPI(title="Conversations with Tyler - Semantic Search", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    top_k: int | None = None


SYSTEM_PROMPT = (
    "You are a research assistant for the podcast 'Conversations with Tyler'. "
    "Answer the user's question using ONLY the provided transcript excerpts. "
    "Synthesize a clear, well-organized answer. Cite specific episodes inline "
    "using the format [Guest Name] when you draw on an excerpt. If the excerpts "
    "do not contain enough information to answer, say so plainly rather than "
    "speculating. Do not invent quotes or episodes."
)


def build_context(hits: list[dict]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        ep = f"Ep. {h['episode_number']}" if h.get("episode_number") else ""
        parts.append(
            f"[Source {i}] {h['guest']} — {h['title']} {ep}\n"
            f"URL: {h['episode_url']}\n"
            f"Excerpt: {h['text']}"
        )
    return "\n\n---\n\n".join(parts)


def retrieve(query: str, top_k: int) -> list[dict]:
    result = STATE["openai"].embeddings.create(
        model=config.EMBED_MODEL, input=[query]
    )
    qvec = np.asarray(result.data[0].embedding, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(qvec)

    scores, rows = STATE["index"].search(qvec, top_k)
    hits = []
    for score, row in zip(scores[0], rows[0]):
        if row < 0:
            continue
        chunk_id = int(STATE["ids"][row])
        chunk = STATE["chunks"].get(chunk_id)
        if chunk:
            hits.append({**chunk, "score": float(score)})
    return hits


def synthesize(query: str, hits: list[dict]) -> str:
    context = build_context(hits)
    message = STATE["anthropic"].messages.create(
        model=config.SYNTH_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n\n"
                    f"Transcript excerpts:\n\n{context}\n\n"
                    "Write a grounded answer that cites the relevant episodes."
                ),
            }
        ],
    )
    return "".join(b.text for b in message.content if b.type == "text")


@app.post("/search")
def search(req: SearchRequest):
    query = req.query.strip()
    if not query:
        return {"answer": "Please enter a question.", "citations": []}

    top_k = req.top_k or config.TOP_K
    hits = retrieve(query, top_k)
    if not hits:
        return {"answer": "No relevant transcript passages were found.", "citations": []}

    answer = synthesize(query, hits)

    citations = [
        {
            "title": h["title"],
            "guest": h["guest"],
            "episode_number": h.get("episode_number"),
            "url": h["episode_url"],
            "chunk_index": h["chunk_index"],
            "score": round(h["score"], 4),
            "excerpt": h["text"][:600] + ("…" if len(h["text"]) > 600 else ""),
        }
        for h in hits
    ]
    return {"answer": answer, "citations": citations}


@app.get("/")
def root():
    return FileResponse(config.STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
