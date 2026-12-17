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


def get_retriever() -> BM25Retriever:
    """Crea (una sola vez) el recuperador sobre el corpus normativo.

    Returns
    -------
    BM25Retriever
        Recuperador listo para buscar.
    """
    global _retriever
    if _retriever is None:
        _retriever = BM25Retriever(load_corpus(config.CORPUS_PATH))
    return _retriever


def build_query(summary: DetectionSummary, inspection: InspectionInput) -> str:
    """Construye la consulta del RAG a partir de las detecciones y el escenario.

    Parameters
    ----------
    summary : DetectionSummary
        Conteos del detector.
    inspection : InspectionInput
        Datos del inspector.

    Returns
    -------
    str
        Consulta para el recuperador.
    """
    parts = [SCENARIO_TERMS[inspection.escenario]]
    parts += [CLASS_QUERY_TERMS.get(c, c.replace("_", " ")) for c in summary.por_clase]
    parts.append("disposición final valorización segregación")
    return " ".join(parts)


def query_normativa(query: str, k: int = 5):
    """Recupera fragmentos normativos para una consulta.

    Parameters
    ----------
    query : str
        Consulta en lenguaje natural.
    k : int, optional
        Número de fragmentos.

    Returns
    -------
    list of NormativeChunk
        Fragmentos recuperados.
    """
    return get_retriever().search(query, k=k)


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
