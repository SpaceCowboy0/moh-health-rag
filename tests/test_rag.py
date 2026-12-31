import hashlib

import numpy as np
import pytest
import requests

from rag import ingest
from rag.answer import answer, has_valid_citations, is_urgent
from rag.index import Index
from rag.text import chunk_words, tokenize


def fake_embed(texts):
    vectors = np.zeros((len(texts), 512))
    for row, text in enumerate(texts):
        for word in tokenize(text):
            vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


CHUNKS = [
    {"text": "Sample text: asthma narrows the airways and causes wheezing.", "title": "Asthma", "url": "u1", "page": 1},
    {"text": "Sample text: eczema makes the skin dry and itchy.", "title": "Eczema", "url": "u2", "page": None},
    {"text": "نص تجريبي: السكري مرض مزمن يرفع مستوى السكر في الدم.", "title": "السكري", "url": "u3", "page": 2},
]


@pytest.fixture
def index():
    return Index.build(CHUNKS, fake_embed)


def test_arabic_spelling_variants_match():
    assert tokenize("الأدوية") == tokenize("أدويه")


def test_chunks_overlap_and_cover_everything():
    chunks = chunk_words(" ".join(map(str, range(200))), 80, 20)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[-1].split()[-1] == "199"


def test_search_english_and_arabic(index):
    assert index.search("eczema dry skin", min_similarity=0.1)[0]["title"] == "Eczema"
    assert index.search("ما هو السكري", min_similarity=0.1)[0]["title"] == "السكري"


def test_save_and_load(index, tmp_path):
    index.save(tmp_path)
    assert Index.load(tmp_path, fake_embed).search("asthma wheezing", min_similarity=0.1)[0]["title"] == "Asthma"


def test_unrelated_question_is_refused(index):
    result = answer("football results yesterday", index, generate=lambda *a: pytest.fail("model was called"))
    assert result["mode"] == "not_found"


def test_generated_answer_needs_valid_citation(index):
    ask = "eczema makes the skin dry and itchy"
    assert answer(ask, index, generate=lambda *a: "Dry skin [1].")["mode"] == "generated"
    assert answer(ask, index, generate=lambda *a: "Dry skin.")["mode"] == "passages_only"
    assert not has_valid_citations("Text [9].", 4)


def test_falls_back_when_model_is_offline(index):
    def offline(*args):
        raise requests.ConnectionError

    result = answer("eczema makes the skin dry and itchy", index, generate=offline)
    assert result["mode"] == "passages_only" and result["passages"]


def test_urgent_questions():
    assert is_urgent("عندي ألم في الصدر")
    assert is_urgent("I have chest pain")
    assert not is_urgent("What is eczema?")


def test_html_and_pdf_extraction(tmp_path):
    from reportlab.pdfgen import canvas

    page = tmp_path / "page"
    page.write_text("<nav>menu</nav><main><h1>Asthma</h1><p>Sample body</p><script>x</script></main>", encoding="utf-8")
    assert ingest.extract_pages(page) == [(None, "Asthma Sample body")]

    pdf = tmp_path / "file"
    drawing = canvas.Canvas(str(pdf))
    for text in ("First page", "Second page"):
        drawing.drawString(72, 700, text)
        drawing.showPage()
    drawing.save()
    assert ingest.extract_pages(pdf) == [(1, "First page"), (2, "Second page")]
