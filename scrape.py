"""Phase 1 - scrape Conversations with Tyler episodes into SQLite.

Steps:
  1. Honor robots.txt.
  2. Scrape the episode index for URLs, titles, and guest names.
  3. Fetch each episode page and extract the transcript text. The transcript
     lives in the `div.text-block` containing the most speaker labels
     (<strong>SPEAKER:</strong> ... ). Speaker labels are preserved inline.
  4. Clean whitespace, drop the non-transcript intro blurb.
  5. Chunk into ~400-token overlapping segments and store with metadata.

Idempotent and re-runnable:
  - Episodes already having a transcript are skipped unless --force.
  - Re-chunking deletes prior chunks for the episode first.

Usage:
  python scrape.py                # scrape new/missing episodes
  python scrape.py --force        # re-scrape everything
  python scrape.py --limit 5      # scrape only the first 5 (useful for testing)
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import time
import urllib.robotparser
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": config.USER_AGENT})
    return s


def check_robots(session: requests.Session) -> urllib.robotparser.RobotFileParser:
    # Fetch robots.txt through our own session: the site 403s urllib's default
    # User-Agent, which would make RobotFileParser.read() disallow everything.
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(urljoin(config.BASE_URL, "/robots.txt"))
    try:
        resp = session.get(urljoin(config.BASE_URL, "/robots.txt"), timeout=30)
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
        else:
            print(f"[warn] robots.txt returned {resp.status_code}; assuming allowed")
            rp.allow_all = True
    except Exception as exc:  # pragma: no cover - network hiccup
        print(f"[warn] could not read robots.txt ({exc}); assuming allowed")
        rp.allow_all = True
    return rp


def allowed(rp: urllib.robotparser.RobotFileParser, url: str) -> bool:
    try:
        return rp.can_fetch(config.USER_AGENT, url)
    except Exception:
        return True


def fetch(session: requests.Session, url: str) -> str:
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    return resp.text


# --- Index parsing -----------------------------------------------------------
def parse_episode_index(html: str) -> list[dict]:
    """Return [{url, title, guest, episode_number}] for every episode tile."""
    soup = BeautifulSoup(html, "html.parser")
    episodes: dict[str, dict] = {}

    for article in soup.select("article.tile"):
        link = article.find("a", href=re.compile(r"^/episodes/[^/]+/?$"))
        if not link:
            continue
        url = urljoin(config.BASE_URL, link["href"])

        guest_el = article.select_one(".tile__guest")
        guest = guest_el.get_text(strip=True) if guest_el else None

        # Title lives in an <h3> *without* the tile__guest class:
        #   <h3><a href="/episodes/slug/">Guest on Topic (Ep. N)</a></h3>
        # The header/image anchor concatenates "Episode N" + guest, so we avoid it.
        title = None
        title_link = article.select_one("h3:not(.tile__guest) a[href*='/episodes/']")
        if title_link:
            title = title_link.get_text(strip=True)
        else:
            # Fallback: the episode anchor with the longest text.
            cands = [a.get_text(strip=True) for a in article.find_all("a", href=re.compile(r"/episodes/"))]
            cands = [c for c in cands if c and c != guest]
            title = max(cands, key=len) if cands else (guest or url.rstrip("/").split("/")[-1].replace("-", " ").title())

        num = None
        m = re.search(r"Ep\.\s*(\d+)", title)
        if m:
            num = int(m.group(1))

        episodes[url] = {
            "url": url,
            "title": title,
            "guest": guest,
            "episode_number": num,
        }

    return list(episodes.values())


# --- Transcript extraction ---------------------------------------------------
def extract_transcript(html: str) -> str:
    """Extract the transcript, preserving 'SPEAKER:' labels, dropping the intro."""
    soup = BeautifulSoup(html, "html.parser")

    # Strip elements that never hold transcript content.
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
        tag.decompose()

    blocks = soup.select("div.text-block") or soup.select("div.generic__content")
    if not blocks:
        return ""

    # The transcript block is the one with the most <strong> speaker labels.
    block = max(blocks, key=lambda b: len(b.find_all("strong")))

    paragraphs: list[str] = []
    started = False
    for p in block.find_all("p"):
        text = p.get_text(" ", strip=True)
        if not text:
            continue
        has_speaker = bool(p.find("strong")) and ":" in text[:60]
        # Skip the intro blurb: begin once we hit the first speaker-labeled line.
        if not started:
            if not has_speaker:
                continue
            started = True
        paragraphs.append(text)

    text = "\n\n".join(paragraphs)
    return clean_text(text)


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" ", " ", text)  # non-breaking spaces
    return text.strip()


# --- Chunking ----------------------------------------------------------------
def chunk_text(text: str, size_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size_words - overlap_words)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + size_words]
        if piece:
            chunks.append(" ".join(piece))
        if start + size_words >= len(words):
            break
    return chunks


# --- Persistence -------------------------------------------------------------
def store_episode(conn, ep: dict, transcript: str) -> int:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn.execute(
        """INSERT INTO episodes (url, title, guest, episode_number, transcript, scraped_at)
           VALUES (:url, :title, :guest, :episode_number, :transcript, :scraped_at)
           ON CONFLICT(url) DO UPDATE SET
             title=excluded.title, guest=excluded.guest,
             episode_number=excluded.episode_number,
             transcript=excluded.transcript, scraped_at=excluded.scraped_at""",
        {**ep, "transcript": transcript, "scraped_at": now},
    )

    # Re-chunk cleanly: drop old chunks, insert fresh ones.
    conn.execute("DELETE FROM chunks WHERE episode_url = ?", (ep["url"],))
    chunks = chunk_text(transcript, config.CHUNK_WORDS, config.OVERLAP_WORDS)
    conn.executemany(
        "INSERT INTO chunks (episode_url, chunk_index, text) VALUES (?, ?, ?)",
        [(ep["url"], i, c) for i, c in enumerate(chunks)],
    )
    conn.commit()
    return len(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-scrape episodes that already have a transcript")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N episodes")
    args = parser.parse_args()

    session = make_session()
    rp = check_robots(session)
    conn = config.get_db()

    if not allowed(rp, config.EPISODES_INDEX_URL):
        print("[error] robots.txt disallows the episode index; aborting.")
        return 1

    print(f"Fetching episode index: {config.EPISODES_INDEX_URL}")
    index_html = fetch(session, config.EPISODES_INDEX_URL)
    episodes = parse_episode_index(index_html)
    print(f"Found {len(episodes)} episodes.")

    if args.limit:
        episodes = episodes[: args.limit]

    existing = {
        row["url"]
        for row in conn.execute(
            "SELECT url FROM episodes WHERE transcript IS NOT NULL AND transcript != ''"
        )
    }

    total_chunks = 0
    for i, ep in enumerate(episodes, 1):
        if ep["url"] in existing and not args.force:
            print(f"[{i}/{len(episodes)}] skip (cached): {ep['guest']}")
            continue
        if not allowed(rp, ep["url"]):
            print(f"[{i}/{len(episodes)}] disallowed by robots.txt: {ep['url']}")
            continue

        try:
            time.sleep(config.REQUEST_DELAY_SECONDS)  # crawl etiquette
            page = fetch(session, ep["url"])
            transcript = extract_transcript(page)
        except Exception as exc:
            print(f"[{i}/{len(episodes)}] ERROR fetching {ep['url']}: {exc}")
            continue

        if not transcript:
            print(f"[{i}/{len(episodes)}] no transcript found: {ep['guest']}")
            continue

        n = store_episode(conn, ep, transcript)
        total_chunks += n
        print(f"[{i}/{len(episodes)}] {ep['guest']!s:<28} {len(transcript):>7} chars -> {n} chunks")

    eps = conn.execute("SELECT COUNT(*) c FROM episodes WHERE transcript != ''").fetchone()["c"]
    chs = conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
    print(f"\nDone. DB now holds {eps} transcripts, {chs} chunks at {config.DB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
