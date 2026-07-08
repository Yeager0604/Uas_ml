"""
sentiment_module.py

Modul sentiment analysis untuk komentar/ulasan konsumen kopi berbahasa Indonesia.

CATATAN PENTING:
Untuk akurasi lebih tinggi di jurnal, disarankan fine-tune IndoBERT
(indobenchmark/indobert-base-p1) seperti yang pernah dipakai pada studi kasus
Bumi Palasari. Namun IndoBERT membutuhkan download model dari HuggingFace Hub,
yang tidak tersedia di lingkungan sandbox ini (tidak ada akses internet ke
huggingface.co). Modul di bawah ini adalah pendekatan lexicon-based sebagai
FALLBACK yang tetap fungsional secara offline dan bisa langsung dipakai.

Untuk produksi/riset akhir, ganti implementasi `predict_sentiment()` dengan:
    from transformers import pipeline
    classifier = pipeline("sentiment-analysis", model="indobenchmark/indobert-base-p1")
"""

import re

POSITIVE_WORDS = {
    "enak", "mantap", "nikmat", "harum", "wangi", "puas", "recommended",
    "rekomendasi", "juara", "top", "favorit", "murah", "ramah", "cepat",
    "bersih", "nyaman", "segar", "istimewa", "terbaik", "hemat", "lezat",
    "worth", "suka", "keren", "oke", "bagus", "asik", "seru",
}

NEGATIVE_WORDS = {
    "pahit", "mahal", "lambat", "kotor", "kecewa", "buruk", "jelek",
    "hambar", "basi", "lama", "kurang", "rugi", "tidak enak", "gk enak",
    "asem", "encer", "kecut", "kacau", "parah", "menyesal", "komplain",
}

NEGATION_WORDS = {"tidak", "bukan", "kurang", "belum", "jangan"}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_sentiment(text: str) -> dict:
    """
    Mengembalikan skor sentimen dalam rentang -1 (sangat negatif) s.d 1 (sangat positif)
    beserta label kategorikal.
    """
    tokens = clean_text(text).split()
    score = 0
    negate = False

    for i, tok in enumerate(tokens):
        if tok in NEGATION_WORDS:
            negate = True
            continue
        if tok in POSITIVE_WORDS:
            score += -1 if negate else 1
            negate = False
        elif tok in NEGATIVE_WORDS:
            score += 1 if negate else -1
            negate = False

    max_possible = max(len(tokens), 1)
    normalized = max(-1.0, min(1.0, score / (max_possible ** 0.5)))

    if normalized > 0.15:
        label = "positive"
    elif normalized < -0.15:
        label = "negative"
    else:
        label = "neutral"

    return {"text": text, "score": round(normalized, 3), "label": label}


def batch_predict(texts: list) -> list:
    return [predict_sentiment(t) for t in texts]


if __name__ == "__main__":
    samples = [
        "Kopinya enak banget dan harganya murah, recommended!",
        "Pelayanan lambat dan kopi terasa pahit, kecewa",
        "Biasa saja, tidak ada yang istimewa",
    ]
    for r in batch_predict(samples):
        print(r)
