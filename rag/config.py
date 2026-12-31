import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
SOURCES = ROOT / "sources.json"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# The embedding model reads about 128 tokens, so chunks stay short.
CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 4
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.40"))
