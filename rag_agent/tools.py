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

    global _retriever, _retriever_mode, _requested_mode
    mode = mode or os.getenv("RETRIEVER", "hybrid")
    if _retriever is None or mode != _requested_mode:
        _requested_mode = mode
        chunks = load_corpus(config.CORPUS_PATH)
        bm25 = BM25Retriever(chunks)
        _retriever, _retriever_mode = bm25, "bm25"
        if mode in ("hybrid", "dense"):
            try:
                from .embeddings import EmbeddingRetriever, HybridRetriever, SentenceTransformerEncoder

                dense = EmbeddingRetriever(chunks, SentenceTransformerEncoder(
                    os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")),
                    cache_dir=config.CORPUS_PATH.parent)
                _retriever = HybridRetriever(bm25, dense) if mode == "hybrid" else dense
                _retriever_mode = mode
            except Exception as exc:  # noqa: BLE001 - sin embeddings se usa BM25
                print(f"[RAG] Embeddings no disponibles ({type(exc).__name__}); se usa BM25.")
    return _retriever


def retriever_mode() -> str:
    """Estrategia de recuperación activa (``hybrid``, ``dense`` o ``bm25``)."""
    return _retriever_mode or "sin inicializar"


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


def query_normativa(query: str, k: int = 5, mode: str = None):
    """Recupera fragmentos normativos para una consulta.

    Parameters
    ----------
    query : str
        Consulta en lenguaje natural.
    k : int, optional
        Número de fragmentos.
    mode : {'hybrid', 'bm25', 'dense'}, optional
        Estrategia de recuperación (ver :func:`get_retriever`).

    Returns
    -------
    list of NormativeChunk
        Fragmentos recuperados.
    """
    return get_retriever(mode).search(query, k=k)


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
