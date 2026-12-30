"""Recuperador léxico BM25 sobre el corpus normativo (sin dependencias externas).

En el CP4 puede complementarse con embeddings (p. ej., ``multilingual-e5-base``
+ FAISS) para una búsqueda híbrida; este BM25 sirve de línea base del RAG.
"""
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .schemas import NormativeChunk

STOPWORDS = set(
    "a al como con de del el en es la las lo los o para por que se segun su sus un una y"
    .split()
)


def tokenize(text: str):
    """Tokeniza en minúsculas, sin tildes y sin palabras vacías.

    Parameters
    ----------
    text : str
        Texto de entrada.

    Returns
    -------
    list of str
        Tokens normalizados (sin palabras vacías y con plurales reducidos).
    """
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [stem(t) for t in re.findall(r"\w+", text) if t not in STOPWORDS]


def stem(token: str) -> str:
    """Normalización mínima de singular y plural en español.

    Quita una ``-s`` final y luego una ``-e`` final, de modo que singular y
    plural lleguen a la misma raíz: "muelle"/"muelles" → "muell",
    "red"/"redes" → "red", "pesquero"/"pesqueros" → "pesquero". Los números y
    los tokens de hasta 3 letras (siglas como "EO" o "PET") no se modifican.

    Parameters
    ----------
    token : str
        Token en minúsculas y sin tildes.

    Returns
    -------
    str
        Raíz normalizada.
    """
    if token.isdigit() or len(token) <= 3:
        return token
    if token.endswith("s"):
        token = token[:-1]
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return token


def load_corpus(path: Path):
    """Carga el corpus JSONL (``id``, ``document``, ``section``, ``text``).

    Parameters
    ----------
    path : pathlib.Path
        Ruta del archivo JSONL.

    Returns
    -------
    list of dict
        Fragmentos del corpus.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class BM25Retriever:
    """Recuperador BM25 clásico.

    Parameters
    ----------
    chunks : list of dict
        Fragmentos del corpus.
    k1, b : float, optional
        Parámetros de BM25.
    """

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c["section"] + " " + c["text"])) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, terms, i: int) -> float:
        doc, length = self.docs[i], self.lengths[i]
        score = 0.0
        for t in terms:
            tf = doc.get(t, 0)
            if tf:
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += self.idf[t] * tf * (self.k1 + 1) / norm
        return score

    def search(self, query: str, k: int = 4):
        """Devuelve los ``k`` fragmentos más relevantes.

        Parameters
        ----------
        query : str
            Consulta en lenguaje natural.
        k : int, optional
            Número de fragmentos.

        Returns
        -------
        list of NormativeChunk
            Fragmentos con puntaje > 0, ordenados de mayor a menor.
        """
        terms = tokenize(query)
        scored = sorted(((self._score(terms, i), i) for i in range(len(self.chunks))), reverse=True)
        return [NormativeChunk(**self.chunks[i], score=round(s, 3)) for s, i in scored[:k] if s > 0]
