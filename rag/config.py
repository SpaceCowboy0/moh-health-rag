import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
SOURCES = ROOT / "sources.json"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
LMSTUDIO_URL = os.getenv("LMSTUDIO_URL", "http://localhost:1234/v1")
LMSTUDIO_MODEL = os.getenv("LMSTUDIO_MODEL")

# The embedding model reads about 128 tokens, so chunks stay short.
CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 4
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.40"))
