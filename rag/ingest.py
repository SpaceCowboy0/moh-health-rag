import json

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from . import config
from .index import Index, load_embedder
from .text import chunk_words, clean


def download(source):
    path = config.RAW_DIR / source["id"]
    if path.exists():
        return path
    response = requests.get(source["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0 (student RAG project)"})
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def extract_pages(path):
    if path.read_bytes()[:1024].lstrip().startswith(b"%PDF"):
        return [(i, clean(p.extract_text() or "")) for i, p in enumerate(PdfReader(path).pages, 1)]
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    body = soup.find("main") or soup.find(id="DeltaPlaceHolderMain") or soup.body or soup
    return [(None, clean(body.get_text(" ")))]


def build_chunks(source, pages):
    return [
        {"text": text, "title": source["title"], "url": source["url"], "page": page}
        for page, content in pages
        for text in chunk_words(content, config.CHUNK_WORDS, config.CHUNK_OVERLAP)
        if len(text.split()) >= 5
    ]


def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    chunks = []
    for source in json.loads(config.SOURCES.read_text(encoding="utf-8")):
        try:
            found = build_chunks(source, extract_pages(download(source)))
        except Exception as error:
            print(f"SKIPPED {source['id']}: {error}")
            continue
        print(f"{source['id']}: {len(found)} chunks" + ("" if found else " (no text, probably a scanned file)"))
        chunks += found
    if not chunks:
        raise SystemExit("No documents were indexed.")
    Index.build(chunks, load_embedder()).save(config.INDEX_DIR)
    print(f"Indexed {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
