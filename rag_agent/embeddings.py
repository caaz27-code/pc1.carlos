"""Recuperación densa (embeddings) e híbrida (BM25 + embeddings) para el RAG (CP4).

Diseño
------
- **Modelo de embeddings:** ``intfloat/multilingual-e5-small`` (multilingüe, buen
  desempeño en español, 384 dimensiones, corre en CPU). Usa los prefijos
  ``"query: "`` y ``"passage: "`` que recomienda el modelo.
- **Base vectorial:** matriz NumPy normalizada, guardada en caché en
  ``data/corpus/embeddings_<modelo>.npy``. Con 24 fragmentos, la búsqueda exacta
  por producto punto toma menos de 1 ms; FAISS solo se justificaría con decenas
  de miles de fragmentos.
- **Estrategia híbrida:** *Reciprocal Rank Fusion* (RRF) de los rankings de BM25
  (términos exactos, como números de norma) y de embeddings (sinónimos y paráfrasis).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .schemas import NormativeChunk

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class SentenceTransformerEncoder:
    """Codificador basado en ``sentence-transformers`` (carga diferida).

    Parameters
    ----------
    model_name : str, optional
        Modelo de Hugging Face.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, kind: str = "passage") -> np.ndarray:
        """Convierte textos en vectores normalizados.

        Parameters
        ----------
        texts : list of str
            Textos a codificar.
        kind : {'passage', 'query'}, optional
            Prefijo E5 que corresponde al tipo de texto.

        Returns
        -------
        numpy.ndarray
            Matriz ``(n, d)`` con norma 1 por fila.
        """
        prefixed = [f"{kind}: {t}" for t in texts]
        return np.asarray(self.model.encode(prefixed, normalize_embeddings=True), dtype=np.float32)


class EmbeddingRetriever:
    """Recuperador denso sobre una matriz de embeddings en memoria.

    Parameters
    ----------
    chunks : list of dict
        Fragmentos del corpus.
    encoder : object
        Objeto con método ``encode(texts, kind)`` que devuelve vectores normalizados.
    cache_dir : pathlib.Path, optional
        Carpeta donde guardar la matriz para no recalcularla.
    """

    def __init__(self, chunks, encoder, cache_dir: Path = None):
        self.chunks, self.encoder = chunks, encoder
        texts = [f"{c['section']}. {c['text']}" for c in chunks]
        digest = hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:12]
        name = getattr(encoder, "model_name", "custom").replace("/", "_")
        cache = Path(cache_dir) / f"embeddings_{name}_{digest}.npy" if cache_dir else None
        if cache is not None and cache.exists():
            self.matrix = np.load(cache)
        else:
            self.matrix = encoder.encode(texts, kind="passage")
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.matrix)

    def rank(self, query: str):
        """Devuelve índices y similitudes coseno, de mayor a menor.

        Parameters
        ----------
        query : str
            Consulta en lenguaje natural.

        Returns
        -------
        list of tuple of (int, float)
            ``(índice, similitud)`` para todos los fragmentos.
        """
        q = self.encoder.encode([query], kind="query")[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: str, k: int = 4):
        """Devuelve los ``k`` fragmentos más similares.

        Parameters
        ----------
        query : str
            Consulta.
        k : int, optional
            Número de fragmentos.

        Returns
        -------
        list of NormativeChunk
            Fragmentos con su similitud coseno como puntaje.
        """
        return [NormativeChunk(**self.chunks[i], score=round(s, 4)) for i, s in self.rank(query)[:k]]


class HybridRetriever:
    """Fusión BM25 + embeddings con *Reciprocal Rank Fusion*.

    Parameters
    ----------
    bm25 : rag_agent.retriever.BM25Retriever
        Recuperador léxico.
    dense : EmbeddingRetriever
        Recuperador denso sobre los mismos fragmentos.
    k_rrf : int, optional
        Constante de RRF (60 es el valor estándar de Cormack et al., 2009).
    """

    def __init__(self, bm25, dense, k_rrf: int = 60):
        self.bm25, self.dense, self.k_rrf = bm25, dense, k_rrf
        self.chunks = bm25.chunks

    def search(self, query: str, k: int = 4):
        """Combina ambos rankings y devuelve los ``k`` mejores.

        Parameters
        ----------
        query : str
            Consulta.
        k : int, optional
            Número de fragmentos.

        Returns
        -------
        list of NormativeChunk
            Fragmentos ordenados por puntaje RRF.
        """
        from .retriever import tokenize

        terms = tokenize(query)
        lexical = sorted(range(len(self.chunks)), key=lambda i: -self.bm25._score(terms, i))
        fused = {}
        for ranking in (lexical, [i for i, _ in self.dense.rank(query)]):
            for pos, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.k_rrf + pos + 1)
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [NormativeChunk(**self.chunks[i], score=round(fused[i], 5)) for i in best]
