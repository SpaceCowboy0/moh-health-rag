import json

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .text import tokenize


def load_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBED_MODEL)
    return lambda texts: model.encode(texts, normalize_embeddings=True)


class Index:
    def __init__(self, chunks, vectors, embed):
        self.chunks = chunks
        self.vectors = vectors
        self.embed = embed
        self.bm25 = BM25Okapi([tokenize(c["text"]) or [""] for c in chunks])

    @classmethod
    def build(cls, chunks, embed):
        return cls(chunks, np.asarray(embed([c["text"] for c in chunks]), dtype="float32"), embed)

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder, embed):
        chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return cls(chunks, np.load(folder / "vectors.npy"), embed)

    def search(self, question, top_k=config.TOP_K, min_similarity=config.MIN_SIMILARITY):
        similarity = self.vectors @ np.asarray(self.embed([question]))[0]
        if similarity.max() < min_similarity:
            return []
        keyword = self.bm25.get_scores(tokenize(question))
        fused = np.zeros(len(self.chunks))
        for scores in (similarity, keyword):
            for rank, i in enumerate(np.argsort(-scores)):
                if scores is keyword and scores[i] <= 0:
                    break
                fused[i] += 1 / (60 + rank)
        best = np.argsort(-fused)[:top_k]
        return [{**self.chunks[i], "similarity": float(similarity[i])} for i in best]
