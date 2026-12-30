"""Herramientas de solo lectura que usa el agente para armar el reporte."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project import config  # noqa: E402

from .retriever import BM25Retriever, load_corpus  # noqa: E402
from .schemas import DetectionSummary, InspectionInput  # noqa: E402

# Términos de búsqueda asociados a cada clase del detector.
CLASS_QUERY_TERMS = {
    "botella_plastico": "botellas PET envases plásticos",
    "bolsa_plastico": "bolsas plásticas plásticos flotantes",
    "envase_rigido": "envases rígidos insumos",
    "fragmento_plastico": "fragmentos plásticos microplásticos",
    "red_cabo_pesca": "redes cabos artes de pesca en desuso pesca",
    "neumatico": "neumáticos fuera de uso",
    "madera": "restos de madera",
    "otro_residuo": "residuos mixtos",
}
SCENARIO_TERMS = {
    "litoral": "litoral playa franja intermareal",
    "muelle": "muelle pesquero portuario dársena",
    "agua": "superficie marina agua flotantes convergencia",
}

_retriever = None
_retriever_mode = None
_requested_mode = None
_bm25 = None
_dense = None

ABSTENTION_MESSAGE = ("No se recuperó normativa pertinente en el corpus para esta consulta. "
                      "Derivar al especialista; el sistema no responde sin fuentes.")


def get_retriever(mode: str = None):
    """Crea (una sola vez) el recuperador sobre el corpus normativo.

    Parameters
    ----------
    mode : {'hybrid', 'bm25', 'dense'}, optional
        Estrategia. Por defecto se lee ``RETRIEVER`` del entorno (``hybrid``). Si
        ``sentence-transformers`` o el modelo de embeddings no están disponibles,
        se usa ``bm25`` y se informa en :func:`retriever_mode`.

    Returns
    -------
    object
        Recuperador con método ``search(query, k)``.
    """
    import os

    global _retriever, _retriever_mode, _requested_mode, _bm25, _dense
    mode = mode or os.getenv("RETRIEVER", "hybrid")
    if _retriever is None or mode != _requested_mode:
        _requested_mode = mode
        chunks = load_corpus(config.CORPUS_PATH)
        bm25 = BM25Retriever(chunks)
        _bm25, _dense = bm25, None
        _retriever, _retriever_mode = bm25, "bm25"
        if mode in ("hybrid", "dense"):
            try:
                from .embeddings import EmbeddingRetriever, HybridRetriever, SentenceTransformerEncoder

                dense = EmbeddingRetriever(chunks, SentenceTransformerEncoder(
                    os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")),
                    cache_dir=config.CORPUS_PATH.parent)
                _retriever = HybridRetriever(bm25, dense) if mode == "hybrid" else dense
                _retriever_mode, _dense = f"{mode}+{dense.backend}", dense
            except Exception as exc:  # noqa: BLE001 - sin embeddings se usa BM25
                print(f"[RAG] Embeddings no disponibles ({type(exc).__name__}); se usa BM25.")
    return _retriever


def retriever_mode() -> str:
    """Estrategia activa: ``bm25``, ``dense+faiss``, ``hybrid+faiss`` o ``...+numpy``."""
    return _retriever_mode or "sin inicializar"


def relevance_thresholds() -> tuple:
    """Umbrales de pertinencia, configurables por entorno.

    Returns
    -------
    tuple of float
        ``(min_bm25, min_sim)``. ``RAG_MIN_BM25`` (por defecto 2.0) es el puntaje
        BM25 mínimo; ``RAG_MIN_SIM`` (por defecto 0.80) es la similitud coseno
        mínima con embeddings E5. Ambos se calibraron o deben calibrarse con
        ``eval/rag_eval.py`` (preguntas en ámbito y fuera de ámbito).
    """
    import os

    return float(os.getenv("RAG_MIN_BM25", "2.0")), float(os.getenv("RAG_MIN_SIM", "0.80"))


def filter_relevant(query: str, chunks):
    """Aplica el umbral de pertinencia a fragmentos ya recuperados.

    Un fragmento se conserva si su puntaje BM25 alcanza ``RAG_MIN_BM25`` **o**
    si su similitud coseno alcanza ``RAG_MIN_SIM`` (cuando hay embeddings). Así
    pasan tanto las coincidencias exactas (números de norma) como las paráfrasis,
    y se descartan los fragmentos que solo comparten palabras sueltas.

    Parameters
    ----------
    query : str
        Consulta original.
    chunks : list of NormativeChunk
        Fragmentos devueltos por el recuperador.

    Returns
    -------
    list of NormativeChunk
        Fragmentos pertinentes, en el mismo orden; lista vacía = abstenerse.
    """
    from .retriever import tokenize

    min_bm25, min_sim = relevance_thresholds()
    terms = tokenize(query)
    index = {c["id"]: i for i, c in enumerate(_bm25.chunks)}
    sims = _dense.similarity(query) if _dense is not None else {}
    return [c for c in chunks
            if _bm25._score(terms, index[c.id]) >= min_bm25 or sims.get(c.id, -1.0) >= min_sim]


MANAGEMENT_QUERY = "segregación recolección EO-RS valorización disposición final autorizada"


def build_queries(summary: DetectionSummary, inspection: InspectionInput):
    """Descompone la consulta del RAG en dos subconsultas.

    1. **Contexto:** escenario + tipos de residuo detectados (¿qué se observa y por qué?).
    2. **Manejo:** reglas de segregación, recolección, valorización y disposición.

    Separarlas evita que los términos genéricos de gestión desplacen a los
    fragmentos del escenario (problema observado con una sola consulta).

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.

    Returns
    -------
    tuple of str
        ``(consulta_contexto, consulta_manejo)``.
    """
    parts = [SCENARIO_TERMS[inspection.escenario]]
    parts += [CLASS_QUERY_TERMS.get(c, c.replace("_", " ")) for c in summary.por_clase]
    return " ".join(parts), MANAGEMENT_QUERY


def build_query(summary: DetectionSummary, inspection: InspectionInput) -> str:
    """Consulta única (contexto + manejo); se conserva para la evaluación comparativa.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.

    Returns
    -------
    str
        Consulta concatenada.
    """
    return " ".join(build_queries(summary, inspection))


def retrieve_context(summary: DetectionSummary, inspection: InspectionInput, k: int = 5, mode: str = None):
    """Recupera ``k`` fragmentos: ``k - 2`` de contexto y 2 de manejo, sin duplicados.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.
    k : int, optional
        Total de fragmentos.
    mode : {'hybrid', 'bm25', 'dense'}, optional
        Estrategia de recuperación.

    Returns
    -------
    list of NormativeChunk
        Fragmentos de contexto seguidos de los de manejo.
    """
    context_q, management_q = build_queries(summary, inspection)
    chunks, seen = [], set()
    for query, n in ((context_q, max(1, k - 2)), (management_q, k)):
        for chunk in query_normativa(query, k=k, mode=mode):
            if chunk.id not in seen and len(chunks) < (max(1, k - 2) if query == context_q else k):
                chunks.append(chunk)
                seen.add(chunk.id)
    return chunks


def query_normativa(query: str, k: int = 5, mode: str = None, gate: bool = True):
    """Recupera fragmentos normativos para una consulta.

    Parameters
    ----------
    query : str
        Consulta en lenguaje natural.
    k : int, optional
        Número de fragmentos.
    mode : {'hybrid', 'bm25', 'dense'}, optional
        Estrategia de recuperación (ver :func:`get_retriever`).
    gate : bool, optional
        Si es ``True``, aplica :func:`filter_relevant`; ``False`` devuelve el
        ranking completo (se usa para medir acierto@k y MRR).

    Returns
    -------
    list of NormativeChunk
        Fragmentos recuperados (posiblemente vacía si nada es pertinente).
    """
    chunks = get_retriever(mode).search(query, k=k)
    return filter_relevant(query, chunks) if gate else chunks


def quality_alerts(summary: DetectionSummary) -> list:
    """Genera alertas de calidad para la revisión humana.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.

    Returns
    -------
    list of str
        Alertas (vacía si no hay observaciones).
    """
    alerts = []
    if summary.total == 0:
        alerts.append("El detector no encontró residuos: confirmar visualmente (posible falso negativo).")
    if summary.baja_confianza:
        alerts.append(f"{summary.baja_confianza} detección(es) con confianza < 0.5: revisar manualmente.")
    if summary.total >= 30:
        alerts.append("Escena con alta densidad de residuos: el conteo puede subestimar objetos superpuestos.")
    return alerts
