import re
import unicodedata

DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
LETTERS = str.maketrans("أإآٱىة", "اااايه")
WORD = re.compile(r"\w+")


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", DIACRITICS.sub("", text)).strip()


def tokenize(text):
    words = WORD.findall(clean(text).lower().translate(LETTERS))
    return [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in words]


def is_arabic(text):
    return len(re.findall(r"[\u0600-\u06ff]", text)) > len(re.findall(r"[A-Za-z]", text))


def chunk_words(text, size, overlap):
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks
